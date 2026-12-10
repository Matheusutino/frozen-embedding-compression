"""Dataset download, uniform preprocessing and preprocessing statistics."""

import csv
import json
import logging
import unicodedata
import urllib.request
import zipfile

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from .config import digest, sha256_file, write_csv, write_json, write_parquet

log = logging.getLogger(__name__)

# Order matters: each example is counted under the first reason that applies.
REASONS = [
    "missing_text",
    "empty_text",
    "missing_label",
    "invalid_label",
    "conflicting_removed",
    "duplicates_removed",
]


def normalize_text(text):
    """Key for duplicate detection only: NFKC plus whitespace collapsing. Case is preserved."""
    return " ".join(unicodedata.normalize("NFKC", text).split())


# --------------------------------------------------------------------------- loading


def _fetch(cfg, spec, name, file):
    if spec["source"] == "hf":
        local = cfg["paths"]["data"] / "raw" / name
        return hf_hub_download(
            spec["repo"], file, repo_type="dataset", revision=spec["revision"], local_dir=local
        )
    path = cfg["paths"]["data"] / "raw" / name / file
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = spec["base_url"].format(repo=spec["repo"], revision=spec["revision"], file=file)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return path


def _class_names(path, column):
    """Names of a Hugging Face ClassLabel column, stored in the parquet schema metadata."""
    meta = pq.read_schema(path).metadata or {}
    info = json.loads(meta.get(b"huggingface", b"{}"))
    return info["info"]["features"][column]["names"]


def _read(spec, path):
    path = str(path)
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    if path.endswith(".jsonl"):
        return pd.read_json(path, lines=True, dtype=False)
    if path.endswith(".tsv"):
        return pd.read_csv(path, sep="\t", keep_default_na=False, quoting=csv.QUOTE_MINIMAL)
    if path.endswith(".zip"):  # Financial PhraseBank: "sentence@label", Latin-1
        text = zipfile.ZipFile(path).read(spec["zip_member"]).decode("iso-8859-1")
        rows = [line.rsplit("@", 1) for line in text.splitlines()]
        return pd.DataFrame(rows, columns=["text", "label"])
    raise ValueError(f"unsupported file: {path}")


def load_raw(cfg, name):
    """Return (frame, class_names, source). Official splits are merged; nothing is dropped."""
    spec = cfg["datasets"][name]
    parts, files, names = [], [], spec.get("labels")
    for split, file in spec["files"].items():
        path = _fetch(cfg, spec, name, file)
        df = _read(spec, path)
        names = names or _class_names(path, spec["label"])
        label = df[spec["label"]]
        if pd.api.types.is_numeric_dtype(label):  # class index -> name; out of range is invalid
            lookup = dict(enumerate(names))
            known = label.map(lambda v, lookup=lookup: lookup.get(v))
            label = known.where(known.notna() | label.isna(), "<" + label.astype(str) + ">")
        parts.append(
            pd.DataFrame(
                {
                    "example_id": [f"{split}-{i}" for i in range(len(df))],
                    "text": df[spec["text"]].to_numpy(),
                    "label_name": label.to_numpy(),
                    "group": df[spec["group"]].astype(str).to_numpy() if "group" in spec else None,
                }
            ).astype({"group": object})
        )
        files.append({"split": split, "file": file, "rows": len(df), "sha256": sha256_file(path)})
    source = {"repo": spec["repo"], "revision": spec["revision"], "files": files}
    return pd.concat(parts, ignore_index=True), list(names), source


# --------------------------------------------------------------------------- preprocessing


def preprocess(raw, class_names):
    """Apply the uniform protocol. Returns (clean, removed, stats)."""
    df = raw.copy()
    reason = pd.Series(None, index=df.index, dtype=object)

    def mark(mask, why):
        reason[mask & reason.isna()] = why

    missing = df["text"].isna()
    key = df["text"].where(~missing, "").map(lambda t: normalize_text(str(t)))
    mark(missing, "missing_text")
    mark(key == "", "empty_text")
    mark(df["label_name"].isna(), "missing_label")
    mark(~df["label_name"].isin(class_names), "invalid_label")

    valid = reason.isna()
    n_labels = df[valid].groupby(key[valid])["label_name"].nunique()
    mark(valid & key.isin(n_labels[n_labels > 1].index), "conflicting_removed")
    valid = reason.isna()
    mark(valid & key.where(valid).duplicated(keep="first"), "duplicates_removed")

    df["normalized_text"] = key
    removed = df[reason.notna()].assign(reason=reason[reason.notna()]).reset_index(drop=True)
    clean = df[reason.isna()].drop(columns="normalized_text").reset_index(drop=True)
    clean["label"] = clean["label_name"].map({c: i for i, c in enumerate(class_names)})

    counts = clean["label_name"].value_counts()
    stats = {"n_original": len(raw)}
    stats |= {f"n_{r}": int((reason == r).sum()) for r in REASONS}
    stats |= {
        "n_removed": len(removed),
        "n_final": len(clean),
        "n_classes": int(counts.size),
        "min_class_size": int(counts.min()),
        "max_class_size": int(counts.max()),
        "imbalance_ratio": float(counts.max() / counts.min()),
    }
    if stats["n_original"] != stats["n_final"] + sum(stats[f"n_{r}"] for r in REASONS):
        raise AssertionError("removal counts are not mutually exclusive")
    return clean, removed, stats


# --------------------------------------------------------------------------- orchestration


def processed_path(cfg, name):
    return cfg["paths"]["data"] / "processed" / f"{name}.parquet"


def load_processed(cfg, name):
    path = processed_path(cfg, name)
    if not path.exists():
        raise FileNotFoundError(f"{name} is not prepared; run: fec prepare --datasets {name}")
    return pd.read_parquet(path)


def fingerprint(df):
    """Identity of the exact examples, labels and order shared by all encoders and methods."""
    return digest([df["example_id"].tolist(), df["text"].tolist(), df["label"].tolist()])


def prepare(cfg, name):
    """Download, verify and preprocess one dataset, writing data/ and results/datasets/."""
    spec = cfg["datasets"][name]
    raw, class_names, source = load_raw(cfg, name)
    clean, removed, stats = preprocess(raw, class_names)
    if (len(raw), stats["n_classes"]) != (spec["expected_rows"], spec["expected_classes"]):
        raise ValueError(
            f"{name}: expected {spec['expected_rows']} rows and {spec['expected_classes']} "
            f"classes, got {len(raw)} and {stats['n_classes']}"
        )
    write_parquet(processed_path(cfg, name), clean)
    write_parquet(cfg["paths"]["data"] / "processed" / f"{name}_removed.parquet", removed)

    source |= {"dataset": name, "expected_rows": spec["expected_rows"], "observed_rows": len(raw)}
    source |= {"group_column": spec.get("group"), "fingerprint": fingerprint(clean)}
    before = raw["label_name"].value_counts()
    after = clean["label_name"].value_counts()
    detail = {
        "source": source,
        "stats": stats,
        "class_distribution": [
            {
                "dataset": name,
                "label": i,
                "label_name": c,
                "n_before": int(before.get(c, 0)),
                "n_after": int(after.get(c, 0)),
            }
            for i, c in enumerate(class_names)
        ],
        "conflicts": _describe_conflicts(name, removed),
    }
    write_json(cfg["paths"]["results"] / "datasets" / "detail" / f"{name}.json", detail)
    log.info("%s: %d -> %d examples, %d classes", name, len(raw), len(clean), stats["n_classes"])
    return clean


def _describe_conflicts(name, removed):
    """One row per conflicting text. The text itself stays in data/, identified by its ids."""
    rows = removed[removed["reason"] == "conflicting_removed"]
    return [
        {
            "dataset": name,
            "n_occurrences": len(g),
            "labels": "|".join(sorted(g["label_name"].unique())),
            "example_ids": "|".join(g["example_id"]),
        }
        for _, g in rows.groupby("normalized_text", sort=True)
    ]


def write_tables(cfg):
    """Collect the per-dataset JSON files into the CSV tables."""
    out = cfg["paths"]["results"] / "datasets"
    details = {}
    for name in cfg["datasets"]:
        path = out / "detail" / f"{name}.json"
        if path.exists():
            details[name] = json.loads(path.read_text())
    write_csv(
        out / "preprocessing_stats.csv",
        pd.DataFrame([{"dataset": n, **d["stats"]} for n, d in details.items()]),
    )
    write_csv(
        out / "class_distribution.csv",
        pd.DataFrame([r for d in details.values() for r in d["class_distribution"]]),
    )
    write_csv(
        out / "conflicting_duplicates.csv",
        pd.DataFrame(
            [r for d in details.values() for r in d["conflicts"]],
            columns=["dataset", "n_occurrences", "labels", "example_ids"],
        ),
    )
    sources = [
        {**{k: v for k, v in d["source"].items() if k != "files"}, **f}
        for d in details.values()
        for f in d["source"]["files"]
    ]
    write_csv(out / "sources.csv", pd.DataFrame(sources))
