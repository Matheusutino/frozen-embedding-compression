"""How much does the upper limit of the C grid (10) constrain each reducer?

Uses the inner split only (fit on inner train, score on validation); the test fold is never read.
Diagnostic output: the benchmark keeps the specified grid.
"""

from frozen_embedding_compression import environment

environment.configure(1, performance_cores=True)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from frozen_embedding_compression.config import load_config, write_csv  # noqa: E402
from frozen_embedding_compression.datasets import load_processed  # noqa: E402
from frozen_embedding_compression.encoders import load_embeddings  # noqa: E402
from frozen_embedding_compression.evaluation import fit_reducer, select_C  # noqa: E402
from frozen_embedding_compression.splits import load_or_create  # noqa: E402

GRID = [1.0, 10.0, 100.0, 1000.0]
CONDITIONS = [("original", 1.0)] + [
    (m, r) for m in ("random_selection", "anova", "gaussian_rp", "pca") for r in (0.5, 0.25)
]


def main():
    cfg = load_config()
    rows = []
    for dataset in ("climate_detection", "banking77"):
        df = load_processed(cfg, dataset)
        y = df["label"].to_numpy()
        roles = load_or_create(cfg, dataset, df)[0][:, 0]
        train, val = roles == "train", roles == "val"
        for encoder in ("granite_small_r2", "gte_modernbert"):
            X = load_embeddings(cfg, encoder, dataset)[0]
            for method, ratio in CONDITIONS:
                reducer, Z, *_ = fit_reducer(method, ratio, X[train], y[train], cfg)
                _, search = select_C(
                    Z, y[train], reducer.transform(X[val]), y[val], y.max() + 1,
                    {**cfg["classifier"], "C": GRID},
                )  # fmt: skip
                scale = float(np.sqrt(((Z - Z.mean(axis=0)) ** 2).sum(axis=1).mean()))
                scores = {f"C={r['C']:g}": r["val_macro_f1"] for r in search}
                rows.append(
                    {"dataset": dataset, "encoder": encoder, "method": method, "ratio": ratio,
                     "rms_norm": scale, **scores}
                )  # fmt: skip
    table = pd.DataFrame(rows)
    table["gain_above_10_pp"] = 100 * (table[["C=100", "C=1000"]].max(axis=1) - table["C=10"])
    write_csv(cfg["paths"]["results"] / "calibration" / "c_grid_diagnostic.csv", table)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
