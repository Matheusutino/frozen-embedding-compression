"""Outer folds and inner validation splits, shared by every encoder, method and ratio."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .config import digest, write_csv, write_parquet

TRAIN, VAL, TEST = "train", "val", "test"


def _splitter(n_splits, groups, seed):
    cls = StratifiedKFold if groups is None else StratifiedGroupKFold
    return cls(n_splits=n_splits, shuffle=True, random_state=seed)


def make_roles(y, groups, cfg):
    """Array (n_examples, n_folds) with the role of each example in each outer fold."""
    cv, seed = cfg["cv"], cfg["seed"]
    y = np.asarray(y)
    groups = None if groups is None else np.asarray(groups)
    roles = np.empty((len(y), cv["outer_folds"]), dtype=object)
    outer = _splitter(cv["outer_folds"], groups, seed)
    for k, (dev, test) in enumerate(outer.split(y, y, groups)):
        g_dev = None if groups is None else groups[dev]
        inner = _splitter(cv["inner_folds"], g_dev, seed)
        train, val = next(inner.split(dev, y[dev], g_dev))
        roles[test, k] = TEST
        roles[dev[train], k] = TRAIN
        roles[dev[val], k] = VAL
    check_roles(roles, y, groups)
    return roles


def check_roles(roles, y, groups):
    """Raise if any partition is incomplete, leaks a group or misses a class."""
    if not np.isin(roles, [TRAIN, VAL, TEST]).all():
        raise AssertionError("example without a role")
    if not ((roles == TEST).sum(axis=1) == 1).all():
        raise AssertionError("each example must be tested exactly once")
    classes = set(np.unique(y))
    for k in range(roles.shape[1]):
        for role in (TRAIN, VAL, TEST):
            if set(np.unique(y[roles[:, k] == role])) != classes:
                raise AssertionError(f"fold {k}: class missing from {role}")
        if groups is not None:
            sets = [set(groups[roles[:, k] == r]) for r in (TRAIN, VAL, TEST)]
            if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
                raise AssertionError(f"fold {k}: group shared between partitions")


def load_or_create(cfg, name, df):
    """Return (roles, fingerprint). Stored splits are never silently replaced."""
    path = cfg["paths"]["results"] / "splits" / f"{name}.parquet"
    groups = None if df["group"].isna().all() else df["group"].to_numpy()
    roles = make_roles(df["label"].to_numpy(), groups, cfg)
    columns = [f"fold_{k}" for k in range(roles.shape[1])]
    table = pd.DataFrame(roles, columns=columns)
    table.insert(0, "example_id", df["example_id"].to_numpy())
    if path.exists():
        stored = pd.read_parquet(path)
        if stored.astype(str).to_numpy().tolist() != table.astype(str).to_numpy().tolist():
            raise RuntimeError(
                f"{path} differs from the splits implied by the current data/config. "
                "Delete it (and the dependent results) to adopt the new splits."
            )
    else:
        write_parquet(path, table)
    return roles, digest(table.astype(str).to_numpy().tolist())


def write_summary(cfg, names, load):
    """CSV with the size and class coverage of every partition."""
    rows = []
    for name in names:
        df = load(cfg, name)
        roles, _ = load_or_create(cfg, name, df)
        grouped = df["group"].notna().all()
        for k in range(roles.shape[1]):
            for role in (TRAIN, VAL, TEST):
                part = df[roles[:, k] == role]
                rows.append(
                    {
                        "dataset": name,
                        "fold": k,
                        "partition": role,
                        "n": len(part),
                        "fraction": len(part) / len(df),
                        "min_class_size": int(part["label"].value_counts().min()),
                        "n_groups": part["group"].nunique() if grouped else None,
                    }
                )
    write_csv(cfg["paths"]["results"] / "datasets" / "split_summary.csv", pd.DataFrame(rows))
