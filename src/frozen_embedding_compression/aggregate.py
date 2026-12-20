"""Collect condition records and build the tables that answer RQ1-RQ4."""

import json
import logging

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .config import write_csv, write_parquet
from .runner import config_id

log = logging.getLogger(__name__)

BLOCK = ["dataset", "encoder"]
CONDITION = [*BLOCK, "method", "family", "ratio"]
PAIRS = [("anova", "random_selection"), ("pls", "pca"), ("supervised_umap", "umap")]
METRICS = [
    "macro_f1",
    "accuracy",
    "delta_macro_f1_pp",
    "macro_f1_retention",
    "reducer_fit_seconds",
    "transform_seconds",
    "classifier_fit_seconds",
    "classifier_predict_seconds",
    "downstream_seconds",
    "transform_ms_per_1k",
    "downstream_ms_per_1k",
    "original_embedding_bytes",
    "reduced_embedding_bytes",
    "reducer_pickle_bytes",
    "reducer_float32_bytes",
]


def add_relative(records):
    """Delta (percentage points) and retention (%) against Original on the same fold."""
    key = [*BLOCK, "fold"]
    base = records.loc[records["method"] == "original", [*key, "macro_f1"]]
    out = records.merge(
        base.rename(columns={"macro_f1": "f1_original"}), on=key, how="left", validate="m:1"
    )
    out["delta_macro_f1_pp"] = 100 * (out["macro_f1"] - out["f1_original"])
    out["macro_f1_retention"] = 100 * (out["macro_f1"] / out["f1_original"])
    return out


def summarize(folds):
    """Mean and sample standard deviation (ddof=1) over the outer folds."""
    g = folds.groupby(CONDITION, sort=False)
    out = g[METRICS].agg(["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out.insert(0, "n_folds", g.size())
    return out.reset_index()


def average_ranks(summary, n_reducers):
    """Rank reducers by mean Macro-F1 in each dataset x encoder x ratio block (1 = best).

    Incomplete blocks are skipped: ranks over different method sets are not comparable.
    """
    df = summary[summary["method"] != "original"].copy()
    by = [*BLOCK, "ratio"]
    df = df[df.groupby(by)["method"].transform("nunique") == n_reducers]
    if df.empty:
        return pd.DataFrame(columns=["ratio", "method", "average_rank", "n_blocks"])
    df["rank"] = df.groupby(by)["macro_f1_mean"].rank(ascending=False, method="average")
    out = df.groupby(["ratio", "method"])["rank"].agg(average_rank="mean", n_blocks="size")
    overall = df.groupby("method")["rank"].agg(average_rank="mean", n_blocks="size")
    overall.index = pd.MultiIndex.from_product([["all"], overall.index], names=["ratio", "method"])
    return pd.concat([out.reset_index().astype({"ratio": object}), overall.reset_index()])


def holm(p):
    """Holm step-down adjusted p-values. NaN entries are not tests and stay NaN."""
    p = np.asarray(p, dtype=float)
    out, tests, running = np.full(len(p), np.nan), np.flatnonzero(~np.isnan(p)), 0.0
    for rank, i in enumerate(tests[np.argsort(p[tests])]):
        running = max(running, (len(tests) - rank) * p[i])
        out[i] = min(1.0, running)
    return out


def paired_comparisons(summary):
    """Supervised minus unsupervised counterpart, paired by dataset x encoder x ratio.

    Holm correction: over the pair x level tests, and separately over the pooled ("all") tests.
    """
    f1 = summary.pivot_table(index=[*BLOCK, "ratio"], columns="method", values="macro_f1_mean")
    rows = []
    for a, b in PAIRS:
        if a not in f1 or b not in f1:
            continue
        diff = (100 * (f1[a] - f1[b])).dropna().rename("diff").reset_index()
        for ratio, d in [*diff.groupby("ratio"), ("all", diff)]:
            per_dataset = d.groupby("dataset")["diff"].mean()  # encoders/ratios not independent
            testable = len(per_dataset) >= 6 and (per_dataset != 0).any()
            rows.append(
                {
                    "supervised": a,
                    "unsupervised": b,
                    "ratio": ratio,
                    "n_blocks": len(d),
                    "n_datasets": len(per_dataset),
                    "mean_diff_pp": d["diff"].mean(),
                    "median_diff_pp": d["diff"].median(),
                    "wins": int((d["diff"] > 0).sum()),
                    "ties": int((d["diff"] == 0).sum()),
                    "losses": int((d["diff"] < 0).sum()),
                    "wilcoxon_p_datasets": wilcoxon(per_dataset).pvalue if testable else np.nan,
                }
            )
    out = pd.DataFrame(rows)
    if len(out):
        pooled = out["ratio"].astype(str) == "all"
        out["wilcoxon_p_holm"] = out.groupby(pooled)["wilcoxon_p_datasets"].transform(holm)
    return out


def pareto(df, quality, cost):
    """True where no other row is at least as good on both axes and better on one."""
    q, c = df[quality].to_numpy(), df[cost].to_numpy()
    return [
        not np.any((q >= q[i]) & (c <= c[i]) & ((q > q[i]) | (c < c[i]))) for i in range(len(df))
    ]


def load_records(cfg):
    records, search = [], []
    for path in sorted((cfg["paths"]["results"] / "raw").glob("*/*/*/fold_*/record.json")):
        item = json.loads(path.read_text())
        method = item["record"]["method"]
        if method not in cfg["methods"] or item["record"]["config_id"] != config_id(cfg, method):
            raise RuntimeError(
                f"{path} was produced by a different configuration; rerun that condition "
                "with `fec run` or remove it before aggregating"
            )
        records.append(item["record"])
        search.extend(item["c_search"])
    if not records:
        raise FileNotFoundError("no results yet; run: fec run ...")
    return pd.DataFrame(records), pd.DataFrame(search)


def load_predictions(cfg):
    parts = []
    for path in sorted((cfg["paths"]["results"] / "raw").glob("*/*/*/fold_*/record.json")):
        keys = json.loads(path.read_text())["record"]
        part = pd.read_parquet(path.with_name("predictions.parquet"))
        for i, k in enumerate(["dataset", "encoder", "method", "ratio", "fold"]):
            part.insert(i, k, keys[k])
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def aggregate(cfg):
    results = cfg["paths"]["results"]
    out = results / "tables"
    records, search = load_records(cfg)
    folds = add_relative(records)
    summary = summarize(folds)

    write_csv(out / "fold_results.csv", folds)
    write_csv(out / "c_search.csv", search)
    write_csv(out / "summary.csv", summary)
    write_parquet(out / "predictions.parquet", load_predictions(cfg))

    expected = cfg["cv"]["outer_folds"]
    partial = int((summary["n_folds"] < expected).sum())
    if partial:
        log.warning("%d of %d conditions have fewer than %d folds", partial, len(summary), expected)

    by = ["method", "family", "ratio"]
    reducers = summary[summary["method"] != "original"]
    ranks = average_ranks(summary, len(cfg["methods"]) - 1)
    write_csv(results / "rq2_supervision" / "average_rank.csv", ranks)

    def perf(keys):
        g = reducers.groupby(keys, sort=False)
        table = g[["macro_f1_mean", "delta_macro_f1_pp_mean", "macro_f1_retention_mean"]].mean()
        table["delta_macro_f1_pp_worst"] = g["delta_macro_f1_pp_mean"].min()
        table["n_blocks"] = g.size()
        return table.reset_index()

    write_csv(results / "rq1_compression" / "compression.csv", perf(by))
    write_csv(results / "rq2_supervision" / "paired_comparisons.csv", paired_comparisons(summary))
    write_csv(results / "rq3_datasets_encoders" / "by_dataset.csv", perf(["dataset", *by]))
    write_csv(results / "rq3_datasets_encoders" / "by_encoder.csv", perf(["encoder", *by]))

    cost = [
        "reducer_fit_seconds_mean",
        "classifier_fit_seconds_mean",
        "transform_ms_per_1k_mean",
        "downstream_ms_per_1k_mean",
        "reduced_embedding_bytes_mean",
        "reducer_float32_bytes_mean",
        "reducer_pickle_bytes_mean",
    ]
    quality = ["macro_f1_mean", "macro_f1_retention_mean"]
    rq4 = summary.groupby(by, sort=False)[quality + cost].mean().reset_index()
    rq4["pareto_downstream_time"] = pareto(rq4, quality[0], "downstream_ms_per_1k_mean")
    rq4["pareto_fit_time"] = pareto(rq4, quality[0], "reducer_fit_seconds_mean")
    write_csv(results / "rq4_cost" / "tradeoff.csv", rq4)
    log.info("%d fold results -> %s", len(folds), out)
    return folds, summary
