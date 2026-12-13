"""Run the benchmark on a Kaggle CPU notebook. Standard library only.

Kaggle uploads just this file, so the options live in SETTINGS: edit them before
`kaggle kernels push`. The defaults run the 22-condition integration test.
"""

import base64
import csv
import datetime as dt
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

SETTINGS = {
    "repo": "https://github.com/Matheusutino/frozen-embedding-compression.git",
    "ref": "main",  # branch, tag or full 40-character commit SHA
    # None selects every value in configs/benchmark.yaml.
    "datasets": ["climate_detection"],
    "encoders": ["granite_small_r2"],
    "methods": None,
    "ratios": None,
    "folds": [0],
    # Kaggle stops CPU sessions at 12 h. Stopping earlier guarantees that the state is saved.
    "max_hours": 11.0,
    # Run the tests and fail the notebook unless every verification passes.
    "verify": True,
    # Labels of Kaggle Secrets (never the values). None when not needed.
    "github_secret": None,  # only for a private repository
    "hf_secret": None,  # only for gated models
    # Text that the CPU model must contain, e.g. "Xeon"; on another CPU the notebook stops at once.
    "require_cpu": None,
}
SETTINGS.update(json.loads(os.environ.get("FEC_KAGGLE_SETTINGS", "{}")))

KAGGLE = Path(os.environ.get("FEC_KAGGLE_ROOT", "/kaggle"))
INPUT, WORK = KAGGLE / "input", KAGGLE / "working"
SCRATCH = Path(os.environ.get("FEC_KAGGLE_SCRATCH", "/tmp/fec"))  # lost with the session
REPO, STORAGE = SCRATCH / "repo", SCRATCH / "storage"
ARCHIVE, MARKER = "fec_storage.tar", "fec_storage.json"
UV_VERSION = "0.11.24"
EXPORT_RESERVE_HOURS = 0.25

START = time.monotonic()
REDACT = []  # secret strings, replaced by *** in everything that is printed or logged
STAGES = {}


# ------------------------------------------------------------------ logging and processes


def say(message):
    for secret in REDACT:
        message = message.replace(secret, "***")
    print(message, flush=True)
    with open(WORK / "logs" / "kaggle.log", "a") as f:
        f.write(message + "\n")


def clean_env(**extra):
    """Environment for child processes, without Kaggle's tokens and its Python path."""
    drop = re.compile(r"^(KAGGLE_|PYTHONPATH$|PYTHONHOME$|VIRTUAL_ENV$)|TOKEN|SECRET|PASSWORD")
    env = {k: v for k, v in os.environ.items() if not drop.search(k)}
    env |= {
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HOME": str(SCRATCH / "hf"),
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "UV_NO_PROGRESS": "1",
        "PYTHONUNBUFFERED": "1",
        "FEC_STORAGE": str(STORAGE),
    }
    return env | extra


def sh(stage, command, check=True, **env):
    """Stream a command to the log. Returns (exit code, output)."""
    say(f"\n=== {stage}: {' '.join(map(str, command))}")
    start, lines = time.monotonic(), []
    cwd = REPO if REPO.exists() else SCRATCH
    process = subprocess.Popen(
        list(map(str, command)),
        cwd=cwd,
        env=clean_env(**env),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    for line in process.stdout:
        lines.append(line)
        say(line.rstrip())
    code = process.wait()
    STAGES[stage] = {"seconds": round(time.monotonic() - start, 1), "exit_code": code}
    if check and code:
        raise RuntimeError(f"stage '{stage}' failed with exit code {code}")
    return code, "".join(lines)


def get_secret(label):
    if not label:
        return None
    from kaggle_secrets import UserSecretsClient

    try:
        value = UserSecretsClient().get_secret(label)
    except Exception as error:
        raise RuntimeError(
            f"Kaggle Secret '{label}' is not available ({type(error).__name__}). Attach it in the "
            "notebook editor, Add-ons > Secrets, and run the notebook from there."
        ) from None
    REDACT.append(value)
    return value


# ------------------------------------------------------------------ machine


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def meminfo():
    rows = dict(line.split(":", 1) for line in read("/proc/meminfo").splitlines())
    return {k: 1024 * int(v.split()[0]) for k, v in rows.items() if v.strip().endswith("kB")}


def resources():
    """CPU, memory and disk, honouring affinity and cgroup limits."""
    cpus = sorted(os.sched_getaffinity(0))
    topology = "/sys/devices/system/cpu/cpu{}/topology/{}"
    cores = {tuple(read(topology.format(c, f)) for f in ("physical_package_id", "core_id"))
             for c in cpus}  # fmt: skip
    physical = len(cores) if ("", "") not in cores else max(1, len(cpus) // 2)
    quota = read("/sys/fs/cgroup/cpu.max").split()
    limit = int(quota[0]) / int(quota[1]) if quota and quota[0] != "max" else len(cpus)
    ram = meminfo()["MemTotal"]
    cgroup_ram = read("/sys/fs/cgroup/memory.max")
    if cgroup_ram.isdigit():
        ram = min(ram, int(cgroup_ram))
    model = re.search(r"model name\s*:\s*(.+)", read("/proc/cpuinfo"))
    return {
        "cpu": model.group(1) if model else None,
        "logical_cpus": len(cpus),
        "physical_cores": physical,
        "cpu_quota": limit,
        "ram_gb": round(ram / 1e9, 1),
        "free_working_gb": round(shutil.disk_usage(WORK).free / 1e9, 1),
        "free_scratch_gb": round(shutil.disk_usage(SCRATCH).free / 1e9, 1),
        # One thread per physical core: hyper-threads share the vector units torch saturates.
        # Reducers and classifier always use 1 thread; that is part of the protocol.
        "encoder_threads": max(1, min(physical, int(limit))),
        "accelerators": glob.glob("/dev/nvidia[0-9]*") + glob.glob("/dev/accel*"),
        "tpu_environment": bool(os.environ.get("TPU_NAME")),
    }


class MemoryMonitor(threading.Thread):
    """Samples used memory (total - available) once per second."""

    def __init__(self):
        super().__init__(daemon=True)
        self.baseline = self.peak = self.used()

    @staticmethod
    def used():
        m = meminfo()
        return m["MemTotal"] - m["MemAvailable"]

    def run(self):
        while True:
            self.peak = max(self.peak, self.used())
            time.sleep(1)


# ------------------------------------------------------------------ state between sessions


def restore():
    """Copy the state saved by earlier sessions from /kaggle/input, oldest first."""
    sources = []
    for path in INPUT.rglob(ARCHIVE):
        with tarfile.open(path) as tar:
            marker = json.load(tar.extractfile(MARKER))
        sources.append((marker["created_at"], path))
    for path in INPUT.rglob(MARKER):  # Kaggle Datasets may unpack the archive
        sources.append((json.loads(path.read_text())["created_at"], path.parent))
    for created_at, path in sorted(sources):
        say(f"restoring state of {created_at} from {path}")
        if path.is_dir():
            shutil.copytree(path, STORAGE, dirs_exist_ok=True)
        else:
            with tarfile.open(path) as tar:
                tar.extractall(STORAGE, filter="data")
    if not sources:
        say("no previous state found in /kaggle/input")
    return [{"created_at": c, "path": str(p)} for c, p in sorted(sources)]


def export():
    """Publish the state to /kaggle/working. Called after every stage that costs time."""
    results = STORAGE / "results"
    if results.exists():  # readable copy; per-condition files stay in the archive
        shutil.copytree(
            results, WORK / "results", dirs_exist_ok=True, ignore=shutil.ignore_patterns("raw")
        )
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    (STORAGE / MARKER).write_text(json.dumps({"created_at": now}))
    tmp = SCRATCH / ARCHIVE
    with tarfile.open(tmp, "w") as tar:
        for path in sorted(STORAGE.iterdir()):
            tar.add(path, arcname=path.name)
    part = WORK / f".{ARCHIVE}"
    shutil.move(tmp, part)
    os.replace(part, WORK / ARCHIVE)
    say(f"state saved: {(WORK / ARCHIVE).stat().st_size / 1e6:.1f} MB")


# ------------------------------------------------------------------ verification

PLAN = """
import json, sys
from frozen_embedding_compression.config import load_config
from frozen_embedding_compression.runner import condition_dir, conditions
s, storage = json.loads(sys.argv[1]), sys.argv[2]
cfg = load_config(storage=storage)
pick = lambda axis, options: [o for o in options if s[axis] is None or o in s[axis]]
rows = [
    {"path": str(condition_dir(cfg, d, e, m, r, f) / "record.json"), "dataset": d, "encoder": e,
     "dim": round(cfg["encoders"][e]["dim"] * r)}
    for d in pick("datasets", cfg["datasets"])
    for e in pick("encoders", cfg["encoders"])
    for m, r in conditions(cfg, pick("methods", cfg["methods"]), pick("ratios", cfg["ratios"]))
    for f in pick("folds", range(cfg["cv"]["outer_folds"]))
]
print("PLAN" + json.dumps(rows))
"""


def collect(plan):
    """Finished records of the plan, with the Macro-F1 difference to Original on the same fold."""
    rows = []
    for item in plan:
        if Path(item["path"]).exists():
            record = json.loads(Path(item["path"]).read_text())["record"]
            rows.append(record | {"expected_dim": item["dim"]})
    key = lambda r: (r["dataset"], r["encoder"], r["fold"])  # noqa: E731
    base = {key(r): r["macro_f1"] for r in rows if r["method"] == "original"}
    for r in rows:
        r["delta_pp"] = 100 * (r["macro_f1"] - base[key(r)]) if key(r) in base else None
    return rows


def write_table(rows):
    columns = ["dataset", "encoder", "fold", "method", "ratio", "reduced_dim", "macro_f1",
               "accuracy", "delta_pp", "selected_C", "reducer_fit_seconds", "downstream_seconds",
               "condition_seconds"]  # fmt: skip
    with open(WORK / "conditions.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    if len(rows) > 110:
        return
    say(f"\n{'method':18}{'kept':>6}{'dim':>6}{'macro_f1':>10}{'accuracy':>10}"
        f"{'delta_pp':>10}{'seconds':>10}")  # fmt: skip
    for r in rows:
        delta = "" if r["delta_pp"] is None else f"{r['delta_pp']:+.2f}"
        say(f"{r['method']:18}{r['ratio']:6.0%}{r['reduced_dim']:6d}{r['macro_f1']:10.4f}"
            f"{r['accuracy']:10.4f}{delta:>10}{r['condition_seconds']:10.2f}")  # fmt: skip


# ------------------------------------------------------------------ pipeline


def clone(token):
    env = {"GIT_TERMINAL_PROMPT": "0"}
    if token:  # passed in the environment: never in the URL, the arguments or .git/config
        basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        REDACT.append(basic)
        env |= {
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
            "GIT_CONFIG_VALUE_0": f"AUTHORIZATION: basic {basic}",
        }
    REPO.mkdir(parents=True)
    sh("git init", ["git", "init", "-q"])
    sh("git remote", ["git", "remote", "add", "origin", SETTINGS["repo"]])
    sh("git fetch", ["git", "fetch", "-q", "--depth", "1", "origin", SETTINGS["ref"]], **env)
    sh("git checkout", ["git", "checkout", "-q", "FETCH_HEAD"])
    return sh("git commit", ["git", "rev-parse", "HEAD"])[1].strip()


def install():
    if not shutil.which("uv"):
        sh("install uv", [sys.executable, "-m", "pip", "install", "-q", f"uv=={UV_VERSION}"])
    sh("uv sync", ["uv", "sync", "--frozen"])


def hours_left():
    spent = (time.monotonic() - START) / 3600
    return max(0.0, SETTINGS["max_hours"] - EXPORT_RESERVE_HOURS - spent)


def axes(*names):
    out = []
    for name in names:
        if SETTINGS[name] is not None:
            out += [f"--{name}", *SETTINGS[name]]
    return out


def mtimes(plan):
    return {i["path"]: os.stat(i["path"]).st_mtime_ns for i in plan if os.path.exists(i["path"])}


def pipeline(meta):
    checks = meta["checks"]
    meta["resources"] = machine = resources()
    say(json.dumps(machine, indent=2))
    checks["no_accelerator_device"] = not machine["accelerators"] and not machine["tpu_environment"]
    wanted = SETTINGS["require_cpu"]
    if wanted and wanted not in (machine["cpu"] or ""):
        meta["wrong_cpu"] = True
        say(f"CPU is {machine['cpu']}, not {wanted}: stopping before any work")
        return

    hf_token = get_secret(SETTINGS["hf_secret"])
    hf = {"HF_TOKEN": hf_token} if hf_token else {}
    meta["commit"] = clone(get_secret(SETTINGS["github_secret"]))
    install()
    python = ["uv", "run", "--frozen", "python"]
    fec = ["uv", "run", "--frozen", "fec", "--storage", STORAGE]
    _, out = sh("torch is CPU-only", [*python, "-c",
                "import torch; print(torch.__version__, torch.cuda.is_available())"])  # fmt: skip
    checks["torch_cpu_build"] = "+cpu False" in out
    meta["restored_from"] = restore()

    if SETTINGS["verify"]:
        code, _ = sh("tests (leakage, splits, resume)", ["uv", "run", "--frozen", "pytest", "-q"],
                     check=False)  # fmt: skip
        checks["automated_tests"] = code == 0
    sh("prepare", [*fec, "prepare", *axes("datasets")], **hf)
    if SETTINGS["verify"]:
        audit = ["uv", "run", "--frozen", "pytest", "-q", "-rs", "tests/test_real_data.py"]
        code, _ = sh("audit of the prepared data", audit, check=False)
        checks["data_audit"] = code == 0
    selection = axes("datasets", "encoders")
    tokens_code, _ = sh("tokens", [*fec, "tokens", *selection], check=False, **hf)

    embed = [*fec, "embed", *selection, "--threads", machine["encoder_threads"]]
    embed_code, _ = sh("embed", [*embed, "--max-hours", hours_left()], check=False, **hf)
    export()
    if SETTINGS["verify"]:
        _, out = sh("embed again (cache)", embed, check=False, **hf)
        found = re.findall(r": (\d+) cached, (\d+) to extract", out)
        checks["embedding_cache"] = bool(found) and all(n == "0" for _, n in found)

    _, out = sh("plan", [*python, "-c", PLAN, json.dumps(SETTINGS), STORAGE])
    plan = json.loads(out.split("PLAN", 1)[1])
    before = mtimes(plan)
    meta["conditions"] = {"planned": len(plan), "already_done": len(before)}
    everything = ("datasets", "encoders", "methods", "ratios", "folds")
    run = [*fec, "run", *axes(*everything)]
    if all(SETTINGS[a] is None for a in everything):
        run.append("--all")
    if SETTINGS["verify"]:  # an interrupted run: a few conditions first, the rest afterwards
        partial = [*fec, "run", *axes("datasets", "encoders", "folds"), "--methods", "original"]
        sh("partial run", partial)
        before |= mtimes(plan)
    run_code = 1
    if hours_left() > 0:
        run_code, _ = sh("run", [*run, "--max-hours", hours_left()], check=False)
    after = mtimes(plan)
    checks["resume_recomputes_nothing"] = bool(before) and all(
        after[p] == t for p, t in before.items()
    )

    rows = collect(plan)
    write_table(rows)
    checks["all_conditions_present"] = len(rows) == len(plan)
    checks["dimensions"] = all(r["reduced_dim"] == r["expected_dim"] for r in rows)
    checks["classifiers_converged"] = all(
        r["classifier_converged"] and r["search_all_converged"] for r in rows
    )
    meta["conditions"] |= {"done": len(rows)}
    meta["stage_failed"] = bool(tokens_code or embed_code or (run_code and hours_left() > 0))


def main():
    (WORK / "logs").mkdir(parents=True, exist_ok=True)
    STORAGE.mkdir(parents=True, exist_ok=True)
    monitor = MemoryMonitor()
    monitor.start()
    meta = {
        "started_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "settings": SETTINGS,
        "checks": {},
        "stage_failed": True,
    }
    try:
        pipeline(meta)
    except Exception as error:
        meta["error"] = f"{type(error).__name__}: {error}"
        say(f"ERROR {meta['error']}")
    finally:
        complete = meta.get("conditions", {}).get("done", 0) == meta.get("conditions", {}).get(
            "planned", -1
        )
        passed = all(meta["checks"].values()) or not SETTINGS["verify"]
        if meta.get("wrong_cpu"):
            meta["outcome"] = "wrong_cpu"
        elif meta["stage_failed"] or (complete and not passed):
            meta["outcome"] = "failed"
        else:
            meta["outcome"] = "complete" if complete else "incomplete"
        meta["stages"] = STAGES
        meta["peak_ram_gb"] = round(monitor.peak / 1e9, 2)
        container_peak = read("/sys/fs/cgroup/memory.peak")  # this container only, with file cache
        if container_peak.isdigit():
            meta["container_peak_ram_gb"] = round(int(container_peak) / 1e9, 2)
        meta["baseline_ram_gb"] = round(monitor.baseline / 1e9, 2)
        meta["total_seconds"] = round(time.monotonic() - START, 1)
        text = json.dumps(meta, indent=2)
        for secret in REDACT:
            text = text.replace(secret, "***")
        (WORK / "run_metadata.json").write_text(text + "\n")
        say("\n" + text)
        export()
    say(f"OUTCOME {meta['outcome']}")
    return int(meta["outcome"] == "failed")  # wrong_cpu is a clean stop


if __name__ == "__main__":
    code = main()
    if code:  # a clean return is success; any SystemExit would show as an error on Kaggle
        sys.exit(code)
