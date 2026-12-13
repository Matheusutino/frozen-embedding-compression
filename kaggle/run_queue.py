"""Run the benchmark as several Kaggle notebooks, a few at a time. Standard library only.

    nohup python3 kaggle/run_queue.py --user YOUR_KAGGLE_USERNAME > kaggle_output/queue.log 2>&1 &

A notebook is pushed as soon as a slot is free, and its outputs are downloaded when it ends. The
state is kept in <output>/queue.json, so the same command continues after an interruption.
"""

import argparse
import fcntl
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLI = shlex.split(os.environ.get("FEC_KAGGLE_CLI", "uvx --with six kaggle@2.2.5"))
GRANITE, GTE, NOMIC = "granite_small_r2", "gte_modernbert", "nomic_embed_v1_5"
ALL = [GRANITE, GTE, NOMIC]
# Longest first, which shortens the total time. Every dataset x encoder pair stays in one notebook,
# so that all methods of a pair are timed on the same machine.
JOBS = {
    "fec-banking77-gte": ("banking77", [GTE]),
    "fec-banking77-nomic": ("banking77", [NOMIC]),
    "fec-isear": ("isear", ALL),
    "fec-trec": ("trec", ALL),
    "fec-sms-spam": ("sms_spam", ALL),
    "fec-amazon-counterfactual": ("amazon_counterfactual", ALL),
    "fec-banking77-granite": ("banking77", [GRANITE]),
    "fec-bbc-news-nomic": ("bbc_news", [NOMIC]),
    "fec-financial-phrasebank-nomic": ("financial_phrasebank", [NOMIC]),
    "fec-tweet-eval-irony-nomic": ("tweet_eval_irony", [NOMIC]),
    "fec-climate-detection-nomic": ("climate_detection", [NOMIC]),
    "fec-acl-arc-nomic": ("acl_arc", [NOMIC]),
}
ACTIVE = {"QUEUED", "RUNNING", "CANCEL_REQUESTED"}


def say(message):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


def kaggle(*args):
    try:
        done = subprocess.run(
            [*CLI, *args],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=900,
            check=False,
        )
        return done.stdout + done.stderr
    except subprocess.TimeoutExpired:
        return "timeout"


def status(user, slug):
    """QUEUED, RUNNING, COMPLETE, ERROR... or None when Kaggle gives no status."""
    found = re.findall(r"KernelWorkerStatus\.([A-Z_]+)", kaggle("kernels", "status", f"{user}/{slug}"))  # fmt: skip
    return found[-1] if found else None


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise SystemExit(f"run_experiment.py changed: expected exactly one {old!r}")
    return text.replace(old, new)


def write_job(folder, user, slug, dataset, encoders, ref, cpu=None):
    code = (HERE / "run_experiment.py").read_text()
    code = replace_once(code, '"ref": "main"', f'"ref": "{ref}"')
    code = replace_once(code, '"datasets": ["climate_detection"]', f'"datasets": ["{dataset}"]')
    code = replace_once(code, '"encoders": ["granite_small_r2"]', f'"encoders": {json.dumps(encoders)}')  # fmt: skip
    code = replace_once(code, '"folds": [0]', '"folds": None')
    code = replace_once(code, '"require_cpu": None', f'"require_cpu": {json.dumps(cpu)}')
    meta = json.loads((HERE / "kernel-metadata.json").read_text())
    meta |= {"id": f"{user}/{slug}", "title": slug}
    (folder / "run_experiment.py").write_text(code)
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))


def push(user, job, ref, cpu=None):
    """Push one notebook. True when it is on Kaggle."""
    dataset, encoders = JOBS[job["name"]]
    if job["attempts"] > job.get("cpu_retries", 0) and status(user, job["slug"]) in ACTIVE:
        return True  # an earlier push got through although its answer was lost
    with tempfile.TemporaryDirectory() as folder:
        write_job(Path(folder), user, job["slug"], dataset, encoders, ref, cpu)
        answer = kaggle("kernels", "push", "-p", folder)
    job["attempts"] += 1
    if "successfully pushed" in answer:
        return True
    lines = [line for line in answer.splitlines() if line.strip()]
    say(f"{job['slug']}: not accepted: {' | '.join(lines[:3])[:300] or 'no answer'}")
    if re.search(r"session count|maximum.*session", answer, re.IGNORECASE):
        # Kaggle may refuse a slug for good after this error, so the next attempt uses another one.
        job["slug"] = f"{job['name']}-r{job['attempts']}"
    return False


def download(user, job, output):
    folder = output / job["name"]
    folder.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", f"{user}/{job['slug']}", "-p", str(folder), "-o")
    meta = folder / "run_metadata.json"
    if meta.exists() and (folder / "fec_storage.tar").exists():
        job["outcome"] = json.loads(meta.read_text())["outcome"]
        return True
    return False


def step(user, jobs, ref, output, limit, cpu=None, retry_wait=600):
    """One round: update what is running, download what ended, fill the free slots."""
    for job in jobs:
        if job["state"] == "running":
            now = status(user, job["slug"])
            if now is None:
                say(f"{job['slug']}: no status (network or login?); trying again later")
            elif now not in ACTIVE:
                job |= {"state": "ended", "kaggle_status": now, "ended_at": time.time()}
                say(f"{job['slug']}: {now} after {(time.time() - job['pushed_at']) / 3600:.2f} h")
    running = sum(job["state"] == "running" for job in jobs)
    for job in jobs:
        if running >= limit:
            break
        if job["state"] == "pending" and time.time() >= job.get("not_before", 0):
            if not push(user, job, ref, cpu):
                break
            job |= {"state": "running", "pushed_at": time.time()}
            running += 1
            say(f"{job['slug']}: started ({running}/{limit} slots in use)")
    for job in jobs:
        if job["state"] == "ended":
            job["downloads"] = job.get("downloads", 0) + 1
            if download(user, job, output):
                job["state"] = "done"
                say(f"{job['slug']}: downloaded, outcome {job['outcome']}")
                if job["outcome"] == "wrong_cpu":  # dropped: push a new version after a while
                    job["cpu_retries"] = job.get("cpu_retries", 0) + 1
                    job |= {"state": "pending", "not_before": time.time() + retry_wait}
                    say(
                        f"{job['slug']}: not on {cpu}; retry {job['cpu_retries']} in {retry_wait / 60:.0f} min"
                    )
            elif job["kaggle_status"] != "COMPLETE" and job["downloads"] >= 5:
                job |= {"state": "done", "outcome": "no output"}
                say(f"{job['slug']}: ended as {job['kaggle_status']} without outputs")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--user", required=True, help="Kaggle username")
    parser.add_argument("--limit", type=int, default=5, help="notebooks at the same time")
    parser.add_argument("--ref", help="commit to run (default: HEAD, which must be on GitHub)")
    parser.add_argument("--output", type=Path, default=HERE.parent / "kaggle_output" / "parallel")
    parser.add_argument("--interval", type=float, default=60, help="seconds between checks")
    parser.add_argument("--jobs", nargs="+", choices=list(JOBS), help="only these notebooks")
    parser.add_argument("--require-cpu", help='e.g. "Xeon": notebooks on another CPU are redone')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    lock = open(args.output / "queue.lock", "w")  # noqa: SIM115 (held until exit)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("another queue is already running") from None

    path = args.output / "queue.json"
    if path.exists():
        state = json.loads(path.read_text())
        say(f"continuing the queue of commit {state['ref'][:7]}")
    else:
        git = ["git", "-C", str(HERE), "rev-parse", "HEAD"]
        ref = args.ref or subprocess.run(git, capture_output=True, text=True, check=True).stdout.strip()  # fmt: skip
        names = args.jobs or list(JOBS)
        jobs = [{"name": n, "slug": n, "state": "pending", "attempts": 0} for n in names]
        state = {"ref": ref, "jobs": jobs, "require_cpu": args.require_cpu}

    def save():
        path.with_suffix(".tmp").write_text(json.dumps(state, indent=2))
        path.with_suffix(".tmp").replace(path)

    save()
    while any(job["state"] != "done" for job in state["jobs"]):
        step(
            args.user,
            state["jobs"],
            state["ref"],
            args.output,
            args.limit,
            state.get("require_cpu"),
        )
        save()
        if any(job["state"] != "done" for job in state["jobs"]):
            time.sleep(args.interval)
    bad = [f"{j['slug']} ({j['outcome']})" for j in state["jobs"] if j["outcome"] != "complete"]
    say(f"QUEUE FINISHED: {len(state['jobs']) - len(bad)} of {len(state['jobs'])} complete")
    if bad:
        sys.exit("needs attention: " + ", ".join(bad))


if __name__ == "__main__":
    main()
