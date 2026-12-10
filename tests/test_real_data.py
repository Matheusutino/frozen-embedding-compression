"""Audit of the prepared datasets with a second, plain-Python implementation of the rules."""

import json
import os
import unicodedata
from collections import Counter, defaultdict

import pandas as pd
import pytest

from frozen_embedding_compression.config import load_config
from frozen_embedding_compression.datasets import load_raw, processed_path
from frozen_embedding_compression.encoders import embedding_paths

CFG = load_config(storage=os.environ.get("FEC_STORAGE"))
STATS = CFG["paths"]["results"] / "datasets" / "preprocessing_stats.csv"


def key(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def audit(rows, valid_labels):
    """rows: (id, text, label). Returns (kept ids, Counter of removal reasons)."""
    removed, candidates = Counter(), []
    for i, text, label in rows:
        if pd.isna(text):
            removed["n_missing_text"] += 1
        elif not key(text):
            removed["n_empty_text"] += 1
        elif pd.isna(label):
            removed["n_missing_label"] += 1
        elif label not in valid_labels:
            removed["n_invalid_label"] += 1
        else:
            candidates.append((i, key(text), label))
    labels = defaultdict(set)
    for _, k, label in candidates:
        labels[k].add(label)
    kept, seen = [], set()
    for i, k, _ in candidates:
        if len(labels[k]) > 1:
            removed["n_conflicting_removed"] += 1
        elif k in seen:
            removed["n_duplicates_removed"] += 1
        else:
            seen.add(k)
            kept.append(i)
    return kept, removed


@pytest.mark.parametrize("name", CFG["datasets"])
def test_dataset(name, monkeypatch):
    if not processed_path(CFG, name).exists() or not STATS.exists():
        pytest.skip("run `fec prepare` first")
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    raw, class_names, _ = load_raw(CFG, name)
    clean = pd.read_parquet(processed_path(CFG, name))
    stats = pd.read_csv(STATS).set_index("dataset").loc[name]

    kept, removed = audit(
        zip(raw["example_id"], raw["text"], raw["label_name"], strict=True), set(class_names)
    )
    assert clean["example_id"].tolist() == kept
    reasons = [c for c in stats.index if c.startswith("n_") and c not in
               ("n_original", "n_removed", "n_final", "n_classes")]  # fmt: skip
    assert len(reasons) == 6
    assert {r: stats[r] for r in reasons} == {r: removed[r] for r in reasons}
    assert stats["n_original"] == len(raw) == stats["n_final"] + stats["n_removed"]
    assert stats["n_removed"] == sum(removed.values())

    # Text and label reach the encoder exactly as released.
    source = raw.set_index("example_id").loc[kept]
    assert clean["text"].tolist() == source["text"].tolist()
    assert clean["label_name"].tolist() == source["label_name"].tolist()
    assert [class_names[i] for i in clean["label"]] == clean["label_name"].tolist()

    sizes = Counter(clean["label_name"])
    assert stats["n_classes"] == len(sizes)
    assert (stats["min_class_size"], stats["max_class_size"]) == (
        min(sizes.values()),
        max(sizes.values()),
    )
    assert stats["imbalance_ratio"] == pytest.approx(max(sizes.values()) / min(sizes.values()))

    # Every cached embedding matrix refers to these same rows.
    for encoder in CFG["encoders"]:
        meta = embedding_paths(CFG, encoder, name)[1]
        if meta.exists():
            assert json.loads(meta.read_text())["n_examples"] == len(clean)
