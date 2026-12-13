"""The Kaggle queue against a fake Kaggle: slots, refusals, lost answers and full coverage."""

import importlib.util
import json
from pathlib import Path

from frozen_embedding_compression.config import ROOT, load_config

spec = importlib.util.spec_from_file_location("run_queue", ROOT / "kaggle" / "run_queue.py")
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


class FakeKaggle:
    """Notebooks end after a few status checks. Some pushes are refused or lose their answer."""

    def __init__(self):
        self.left, self.peak, self.calls, self.sources = {}, 0, 0, {}

    def __call__(self, *args):
        action = args[1]
        if action == "push":
            self.calls += 1
            folder = Path(args[3])
            slug = json.loads((folder / "kernel-metadata.json").read_text())["id"].split("/")[1]
            if self.calls == 3:
                return "Kernel push error: Maximum batch CPU session count of 5 reached."
            assert slug not in self.left, "pushed twice"
            self.left[slug] = 2 + len(self.left) % 3
            self.sources[slug] = (folder / "run_experiment.py").read_text()
            self.peak = max(self.peak, sum(n > 0 for n in self.left.values()))
            return "timeout" if self.calls == 5 else "Kernel version 1 successfully pushed."
        slug = args[2].split("/")[1]
        if action == "status":
            if slug not in self.left:
                return "Permission denied"
            self.left[slug] -= 1
            return f'"KernelWorkerStatus.{"RUNNING" if self.left[slug] > 0 else "COMPLETE"}"'
        folder = Path(args[4])
        (folder / "run_metadata.json").write_text('{"outcome": "complete"}')
        (folder / "fec_storage.tar").write_text("")
        return ""


def test_queue_runs_everything_once_within_the_limit(tmp_path, monkeypatch):
    fake = FakeKaggle()
    monkeypatch.setattr(queue, "kaggle", fake)
    jobs = [{"name": n, "slug": n, "state": "pending", "attempts": 0} for n in queue.JOBS]
    for _ in range(100):
        queue.step("user", jobs, "a" * 40, tmp_path, 5)
        if all(job["state"] == "done" for job in jobs):
            break
    assert all(job["outcome"] == "complete" for job in jobs)
    assert len(fake.left) == len(jobs) and fake.peak == 5
    for source in fake.sources.values():
        compile(source, "run_experiment.py", "exec")
        assert "a" * 40 in source and '"folds": None' in source


def test_jobs_use_names_of_the_configuration_without_overlap():
    cfg = load_config()
    pairs = [(d, e) for d, encoders in queue.JOBS.values() for e in encoders]
    assert len(pairs) == len(set(pairs)) == 20
    assert all(d in cfg["datasets"] and e in cfg["encoders"] for d, e in pairs)


def test_queue_redoes_a_notebook_that_landed_on_another_cpu(tmp_path, monkeypatch):
    pushed, outcomes = [], iter(["wrong_cpu", "complete"])

    def kaggle(*args):
        if args[1] == "push":
            pushed.append((Path(args[3]) / "run_experiment.py").read_text())
            return "Kernel version 1 successfully pushed."
        if args[1] == "status":
            return '"KernelWorkerStatus.COMPLETE"'
        folder = Path(args[4])
        (folder / "run_metadata.json").write_text(json.dumps({"outcome": next(outcomes)}))
        (folder / "fec_storage.tar").write_text("")
        return ""

    monkeypatch.setattr(queue, "kaggle", kaggle)
    jobs = [{"name": "fec-trec", "slug": "fec-trec", "state": "pending", "attempts": 0}]
    for _ in range(10):
        queue.step("user", jobs, "a" * 40, tmp_path, 5, cpu="Xeon", retry_wait=0)
        if jobs[0]["state"] == "done":
            break
    assert jobs[0]["outcome"] == "complete" and jobs[0]["cpu_retries"] == 1 and len(pushed) == 2
    assert all('"require_cpu": "Xeon"' in code for code in pushed)
