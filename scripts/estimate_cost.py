"""Extrapolate the cost of the full benchmark from measured calibration timings.

Downstream: for every method x ratio, condition_seconds is modelled as a * n^b * d^c, fitted on the
calibration corners (smallest and largest dataset, 384 and 768 dimensions). The largest dataset
also has the most classes (77), so intermediate datasets tend to be overestimated.
Extraction: tokens divided by the throughput measured for each encoder. An encoder that has not
been measured is extrapolated from gte_modernbert in proportion to its parameter count.
"""

import json

import numpy as np
import pandas as pd

from frozen_embedding_compression.config import ROOT, load_config, write_csv

UNMEASURED_PARAMS = {"nomic_embed_v1_5": 136_731_648}


def main():
    cfg = load_config()
    results, folds = cfg["paths"]["results"], cfg["cv"]["outer_folds"]
    stats = pd.read_csv(results / "datasets" / "preprocessing_stats.csv").set_index("dataset")
    records = [
        json.loads(p.read_text())["record"]
        for p in (results / "calibration" / "raw").glob("*/*/*/fold_*/record.json")
    ]
    cal = pd.DataFrame(records)
    rows = []
    for (method, ratio), g in cal.groupby(["method", "ratio"]):
        if g.groupby(["dataset", "encoder"]).ngroups < 4:
            raise SystemExit(f"incomplete calibration for {method}@{ratio}: run calibrate.sh")
        A = np.column_stack([np.ones(len(g)), np.log(g["n_dev"]), np.log(g["original_dim"])])
        coef, *_ = np.linalg.lstsq(A, np.log(g["condition_seconds"]), rcond=None)
        for dataset, n in stats["n_final"].items():
            for encoder, spec in cfg["encoders"].items():
                x = np.array([1, np.log(0.8 * n), np.log(spec["dim"])])
                rows.append([dataset, encoder, method, ratio, folds * np.exp(x @ coef) / 3600])
    down = pd.DataFrame(rows, columns=["dataset", "encoder", "method", "ratio", "hours"])

    meta = [
        json.loads(p.read_text()) for p in (cfg["paths"]["cache"] / "embeddings").rglob("*.json")
    ]
    meta = pd.DataFrame(meta)
    meta["tokens"] = meta["mean_tokens"] * meta["n_examples"]
    by_encoder = meta.groupby("encoder")[["tokens", "extraction_seconds"]].sum()
    # Slowest observed throughput per encoder, as long texts dominate the remaining work.
    rate = (meta["tokens"] / meta["extraction_seconds"]).groupby(meta["encoder"]).min().to_dict()
    n_params = meta.groupby("encoder")["n_parameters"].first()
    for encoder, params in UNMEASURED_PARAMS.items():
        if encoder not in by_encoder.index:
            rate[encoder] = rate["gte_modernbert"] * n_params["gte_modernbert"] / params
    counts = pd.read_csv(results / "datasets" / "token_stats.csv")
    counts["tokens"] = counts["mean_tokens"] * counts["n_examples"]
    tokens = counts.groupby("dataset")["tokens"].max()  # tokenizers without access: use the others
    extraction = pd.DataFrame(
        [
            [d, e, tokens[d] / rate[e] / 3600, e not in by_encoder.index]
            for d in stats.index
            for e in cfg["encoders"]
        ],
        columns=["dataset", "encoder", "hours", "encoder_not_measured"],
    )
    write_csv(results / "calibration" / "estimate_downstream.csv", down)
    write_csv(results / "calibration" / "estimate_extraction.csv", extraction)

    print(f"Estimates in hours, from {len(cal)} calibration conditions ({ROOT.name})\n")
    print(down.pivot_table(index="method", columns="encoder", values="hours", aggfunc="sum",
                           margins=True).round(2))  # fmt: skip
    print(down.pivot_table(index="dataset", columns="encoder", values="hours", aggfunc="sum",
                           margins=True).round(2))  # fmt: skip
    print(extraction.pivot_table(index="dataset", columns="encoder", values="hours", aggfunc="sum",
                                 margins=True).round(2))  # fmt: skip
    print(
        f"\nconditions: {folds * len(stats) * len(cfg['encoders']) * cal.groupby(['method', 'ratio']).ngroups}"
    )
    print(
        f"total: {down['hours'].sum():.1f} h downstream + {extraction['hours'].sum():.1f} h extraction"
    )


if __name__ == "__main__":
    main()
