"""Configuration loading, paths and small file helpers."""

import hashlib
import json
import os
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "benchmark.yaml"


def load_config(path=None, results=None, storage=None, encoder_threads=None):
    cfg = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text())
    base = Path(storage).resolve() if storage else ROOT
    paths = {k: base / v for k, v in cfg["paths"].items()}
    if results:
        paths["results"] = Path(results).resolve()
    cfg["paths"] = paths
    if encoder_threads:
        cfg["threads"]["encoder"] = encoder_threads
    return cfg


def out_of_time(cfg):
    """True once the optional time budget of this process is spent."""
    return cfg.get("deadline") is not None and time.monotonic() >= cfg["deadline"]


def digest(obj):
    """Short stable hash of a JSON-serialisable object."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic_write(path, write):
    """Call write(tmp_path), then rename: a file that exists is always complete."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{os.getpid()}.{path.name}")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, obj):
    atomic_write(path, lambda p: p.write_text(json.dumps(obj, indent=2) + "\n"))


def write_csv(path, df):
    atomic_write(path, lambda p: df.to_csv(p, index=False))


def write_parquet(path, df):
    atomic_write(path, lambda p: df.to_parquet(p, index=False))
