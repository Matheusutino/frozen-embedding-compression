"""Frozen encoders: token statistics and one-off embedding extraction."""

import json
import logging
import time

import numpy as np
import pandas as pd

from .config import atomic_write, out_of_time, sha256_file, write_csv, write_json
from .datasets import fingerprint, load_processed

log = logging.getLogger(__name__)


def embedding_paths(cfg, encoder, dataset):
    base = cfg["paths"]["cache"] / "embeddings" / encoder
    return base / f"{dataset}.npy", base / f"{dataset}.json"


def load_model(cfg, encoder):
    """Load the pinned checkpoint on CPU in float32 and check it against the config."""
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(cfg["threads"]["encoder"])
    torch.manual_seed(cfg["seed"])
    spec = cfg["encoders"][encoder]
    model = SentenceTransformer(
        spec["repo"],
        revision=spec["revision"],
        device="cpu",
        model_kwargs={"dtype": torch.float32},
    )
    model.eval().requires_grad_(False)
    if model.max_seq_length != spec["max_tokens"]:
        raise ValueError(f"{encoder}: max_seq_length is {model.max_seq_length}")
    return model


def encode(model, spec, texts, batch_size):
    """Official Sentence Transformers pipeline: model pooling, optional prompt, L2 norm."""
    return model.encode(
        texts,
        prompt=spec["prompt"],
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)


def token_stats(tokenizer, spec, texts):
    """Lengths the encoder sees before truncation: prompt and special tokens included."""
    prompt = spec["prompt"] or ""
    ids = tokenizer([prompt + t for t in texts], truncation=False, verbose=False)["input_ids"]
    n = np.array([len(i) for i in ids])
    over = int((n > spec["max_tokens"]).sum())
    return {
        "mean_tokens": float(n.mean()),
        "median_tokens": float(np.median(n)),
        "max_tokens": int(n.max()),
        "encoder_max_tokens": spec["max_tokens"],
        "n_truncated": over,
        "pct_truncated": 100 * over / len(n),
    }


def token_path(cfg, encoder, dataset):
    return cfg["paths"]["cache"] / "tokens" / encoder / f"{dataset}.json"


def compute_token_stats(cfg, encoder, datasets):
    """Token statistics from the pinned tokenizer alone, so no embedding has to exist."""
    from transformers import AutoTokenizer

    spec = cfg["encoders"][encoder]
    tokenizer = AutoTokenizer.from_pretrained(spec["repo"], revision=spec["revision"])
    for dataset in datasets:
        df = load_processed(cfg, dataset)
        stats = token_stats(tokenizer, spec, df["text"].tolist())
        write_json(
            token_path(cfg, encoder, dataset),
            {"dataset": dataset, "encoder": encoder, "n_examples": len(df), **stats},
        )
        log.info("%s/%s: %d texts truncated", encoder, dataset, stats["n_truncated"])


def write_token_table(cfg):
    paths = [token_path(cfg, e, d) for d in cfg["datasets"] for e in cfg["encoders"]]
    rows = [json.loads(p.read_text()) for p in paths if p.exists()]
    if rows:
        write_csv(cfg["paths"]["results"] / "datasets" / "token_stats.csv", pd.DataFrame(rows))


def is_cached(cfg, encoder, dataset):
    npy, meta = embedding_paths(cfg, encoder, dataset)
    if not (npy.exists() and meta.exists()):
        return False
    m = json.loads(meta.read_text())
    spec = cfg["encoders"][encoder]
    same = (m["dataset_fingerprint"], m["revision"], m["prompt"]) == (
        fingerprint(load_processed(cfg, dataset)),
        spec["revision"],
        spec["prompt"],
    )
    if not same:
        log.warning("%s/%s: cached embeddings are stale", encoder, dataset)
    return same


def extract(cfg, encoder, datasets):
    """Extract the missing embeddings of one encoder. Cached pairs are left untouched."""
    todo = [d for d in datasets if not is_cached(cfg, encoder, d)]
    log.info("%s: %d cached, %d to extract", encoder, len(datasets) - len(todo), len(todo))
    if not todo:
        return
    spec = cfg["encoders"][encoder]
    start = time.perf_counter()
    model = load_model(cfg, encoder)
    load_seconds = time.perf_counter() - start
    n_params = sum(p.numel() for p in model.parameters())
    encode(model, spec, ["warm-up sentence"] * 8, 8)

    for dataset in todo:
        if out_of_time(cfg):
            log.warning("time budget spent before %s/%s", encoder, dataset)
            return
        df = load_processed(cfg, dataset)
        texts = df["text"].tolist()
        batch_size = cfg["datasets"][dataset].get("batch_size", 32)
        tokens = token_stats(model.tokenizer, spec, texts)
        start = time.perf_counter()
        x = encode(model, spec, texts, batch_size)
        seconds = time.perf_counter() - start
        if x.shape != (len(df), spec["dim"]) or not np.isfinite(x).all():
            raise ValueError(f"{encoder}/{dataset}: bad embeddings, shape {x.shape}")
        npy, meta = embedding_paths(cfg, encoder, dataset)

        def save(path, array=x):
            with open(path, "wb") as f:
                np.save(f, array)

        atomic_write(npy, save)
        write_json(
            meta,
            {
                "encoder": encoder,
                "repo": spec["repo"],
                "revision": spec["revision"],
                "dataset": dataset,
                "dataset_fingerprint": fingerprint(df),
                "prompt": spec["prompt"],
                "normalized": True,
                "n_examples": len(df),
                "embedding_dim": int(x.shape[1]),
                "n_parameters": n_params,
                "dtype": "float32",
                "embedding_bytes": int(x.nbytes),
                "batch_size": batch_size,
                "threads": cfg["threads"]["encoder"],
                "model_load_seconds": load_seconds,
                "extraction_seconds": seconds,
                "sha256": sha256_file(npy),
                **tokens,
            },
        )
        log.info("%s/%s: %s in %.1fs", encoder, dataset, x.shape, seconds)


def load_embeddings(cfg, encoder, dataset):
    if not is_cached(cfg, encoder, dataset):
        raise FileNotFoundError(
            f"no valid embeddings for {encoder}/{dataset}; "
            f"run: fec embed --encoders {encoder} --datasets {dataset}"
        )
    npy, meta = embedding_paths(cfg, encoder, dataset)
    return np.load(npy), json.loads(meta.read_text())


def write_tables(cfg):
    rows = []
    for encoder in cfg["encoders"]:
        for dataset in cfg["datasets"]:
            _, meta = embedding_paths(cfg, encoder, dataset)
            if meta.exists():
                rows.append(json.loads(meta.read_text()))
    if not rows:
        return
    df = pd.DataFrame(rows)
    tokens = [c for c in df if "token" in c or c == "n_truncated" or c == "pct_truncated"]
    write_csv(
        cfg["paths"]["results"] / "models" / "embedding_extraction.csv", df.drop(columns=tokens)
    )
