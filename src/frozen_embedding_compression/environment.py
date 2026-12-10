"""Thread control and hardware/software record. Imports nothing heavy at module level."""

import os
import platform
import sys
from importlib.metadata import distributions
from pathlib import Path

THREAD_VARS = [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]


def configure(threads, performance_cores=False):
    """Must run before numpy, torch or numba are imported."""
    loaded = {"numpy", "torch", "numba"} & set(sys.modules)
    if loaded:
        raise RuntimeError(f"threads must be set before importing {sorted(loaded)}")
    for var in THREAD_VARS:
        os.environ[var] = str(threads)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if performance_cores:
        cores = performance_core_ids()
        if cores:
            os.sched_setaffinity(0, cores)


def performance_core_ids():
    """Logical CPUs of the performance cores on hybrid Intel chips, else an empty set."""
    path = Path("/sys/devices/cpu_core/cpus")
    if not path.exists():
        return set()
    ids = set()
    for part in path.read_text().strip().split(","):
        low, _, high = part.partition("-")
        ids |= set(range(int(low), int(high or low) + 1))
    return ids


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def describe(cfg):
    import psutil
    from threadpoolctl import threadpool_info

    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": cpu_model(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(),
        "performance_core_cpus": sorted(performance_core_ids()),
        "affinity": sorted(os.sched_getaffinity(0)),
        "ram_bytes": psutil.virtual_memory().total,
        "threads": cfg["threads"],
        "environment": {v: os.environ.get(v) for v in THREAD_VARS},
        "blas": [
            {k: i.get(k) for k in ("user_api", "internal_api", "version", "num_threads")}
            for i in threadpool_info()
        ],
        "packages": dict(sorted((d.metadata["Name"], d.version) for d in distributions())),
    }
