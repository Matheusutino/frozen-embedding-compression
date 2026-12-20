"""Merge the saved states of several Kaggle notebooks into one storage directory and aggregate.

    uv run python kaggle/merge_runs.py kaggle_output/parallel kaggle_output/merged

Every condition lives in its own folder, so condition files never collide; a file present in two
states with different content stops the merge. The statistics tables, which each notebook wrote
for its own datasets only, are rebuilt as the union of all notebooks.
"""

import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import pandas as pd

from frozen_embedding_compression.aggregate import aggregate
from frozen_embedding_compression.config import load_config, write_csv

# Union tables and the columns that identify a row.
TABLES = {
    "results/datasets/preprocessing_stats.csv": ["dataset"],
    "results/datasets/class_distribution.csv": ["dataset", "label"],
    "results/datasets/conflicting_duplicates.csv": None,
    "results/datasets/sources.csv": ["dataset", "split"],
    "results/datasets/split_summary.csv": ["dataset", "fold", "partition"],
    "results/datasets/token_stats.csv": ["dataset", "encoder"],
    "results/models/embedding_extraction.csv": ["dataset", "encoder"],
}
# Rebuilt from the records or specific to one session.
SKIP = (
    "results/tables/",
    "results/rq",
    "results/environment/",
    "results/logs/",
    "fec_storage.json",
)


def main(source, target):
    archives = sorted(Path(source).glob("*/fec_storage.tar"))
    if target.exists():
        raise SystemExit(f"{target} exists; choose a new directory")
    seen, tables = {}, {name: [] for name in TABLES}
    for archive in archives:
        with tarfile.open(archive) as tar:
            for member in tar:
                if not member.isfile():
                    continue
                data = tar.extractfile(member).read()
                if member.name in TABLES:
                    tables[member.name].append(pd.read_csv(io.BytesIO(data)))
                    continue
                if member.name.startswith(SKIP) or "/.cache/" in member.name:  # download timestamps
                    continue
                digest = hashlib.sha256(data).hexdigest()
                if seen.setdefault(member.name, (digest, archive))[0] != digest:
                    raise SystemExit(f"{member.name} differs between {seen[member.name][1]} and {archive}")  # fmt: skip
                path = target / member.name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
    cfg = load_config(storage=target)
    order = {"dataset": list(cfg["datasets"]), "encoder": list(cfg["encoders"])}
    for name, parts in tables.items():
        table = pd.concat(parts, ignore_index=True).drop_duplicates()
        key = TABLES[name]
        if key and table.duplicated(key).any():
            raise SystemExit(f"{name}: different rows for the same {key}")
        for column, values in order.items():  # configuration order, as `fec` writes them
            if column in table:
                table[column] = pd.Categorical(table[column], values, ordered=True)
        table = table.sort_values([c for c in order if c in table], kind="stable")
        write_csv(target / name, table.astype({c: str for c in order if c in table}))
    folds, summary = aggregate(cfg)
    print(json.dumps({"archives": len(archives), "files": len(seen), "fold_results": len(folds),
                      "conditions": len(summary)}))  # fmt: skip


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
