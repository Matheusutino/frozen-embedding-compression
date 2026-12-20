"""Does each compression level differ from Original? One table per encoder, as CSV and LaTeX.

    uv run python scripts/compare_to_original.py

For every encoder and method, a Friedman test over the 10 datasets compares four treatments
(Original, 75%, 50% and 25% retained), using the Macro-F1 averaged over the five folds. When the
Friedman test rejects, a level differs from Original if the average ranks are apart by more than
the Nemenyi critical difference (Demsar, 2006). The Bonferroni-Dunn test against Original and a
Wilcoxon signed-rank test with Holm correction are reported alongside, in the CSV only.

Within one encoder the datasets are independent blocks, which the pooled analysis lacks.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

from frozen_embedding_compression.aggregate import holm
from frozen_embedding_compression.config import load_config, write_csv

ALPHA = 0.05
K = 4  # Original and three compression levels
Q_NEMENYI, Q_BONFERRONI_DUNN = 2.569, 2.394  # alpha = 0.05, k = 4 (Demsar, 2006, table 5)
LEVELS = [0.75, 0.5, 0.25]
METHODS = ["pca", "pls", "anova", "gaussian_rp", "random_selection", "supervised_umap", "umap"]
LABEL = {
    "pca": "PCA",
    "pls": "PLS",
    "anova": "ANOVA",
    "gaussian_rp": "Gaussian RP",
    "random_selection": "Random FS",
    "supervised_umap": "Supervised UMAP",
    "umap": "UMAP",
}
ENCODER = {
    "granite_small_r2": "Granite Small R2",
    "gte_modernbert": "GTE ModernBERT",
    "nomic_embed_v1_5": "Nomic Embed v1.5",
}


def compare(folds):
    f1 = folds.groupby(["dataset", "encoder", "method", "ratio"]).macro_f1.mean()
    delta = folds.groupby(["dataset", "encoder", "method", "ratio"]).delta_macro_f1_pp.mean()
    rows = []
    for encoder in ENCODER:
        original = f1.xs(("original", 1.0), level=("method", "ratio")).xs(encoder, level="encoder")
        for method in METHODS:
            table = pd.DataFrame({"original": original})
            for level in LEVELS:
                table[level] = f1.xs((encoder, method, level), level=("encoder", "method", "ratio"))
            n = len(table)
            _, p_friedman = friedmanchisquare(*[table[c] for c in table])
            ranks = table.rank(axis=1, ascending=False).mean()
            cd_nemenyi = Q_NEMENYI * np.sqrt(K * (K + 1) / (6 * n))
            cd_dunn = Q_BONFERRONI_DUNN * np.sqrt(K * (K + 1) / (6 * n))
            for level in LEVELS:
                d = delta.xs((encoder, method, level), level=("encoder", "method", "ratio"))
                gap = ranks[level] - ranks["original"]
                rejected = p_friedman < ALPHA
                rows.append({
                    "encoder": encoder, "method": method, "ratio": level, "n_datasets": n,
                    "delta_pp_mean": d.mean(), "delta_pp_median": d.median(),
                    "worse": int((d < 0).sum()), "better": int((d > 0).sum()),
                    "friedman_p": p_friedman, "rank_original": ranks["original"],
                    "rank_level": ranks[level], "rank_gap": gap,
                    "nemenyi_cd": cd_nemenyi, "bonferroni_dunn_cd": cd_dunn,
                    "differs_nemenyi": bool(rejected and abs(gap) > cd_nemenyi),
                    "differs_bonferroni_dunn": bool(rejected and abs(gap) > cd_dunn),
                    "wilcoxon_p": wilcoxon(d).pvalue if (d != 0).any() else 1.0,
                })  # fmt: skip
    out = pd.DataFrame(rows)
    # Holm over the 21 method x level tests of each encoder.
    out["wilcoxon_p_holm"] = out.groupby("encoder").wilcoxon_p.transform(holm)
    out["differs_wilcoxon_holm"] = out.wilcoxon_p_holm < ALPHA
    return out


def latex(table):
    """booktabs table: methods x (encoder, level); * marks a Nemenyi difference from Original."""
    cols = len(ENCODER) * len(LEVELS)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        (
            r"\caption{Mean Macro-F1 change (percentage points) against the original embedding, "
            r"over 10 datasets. $^{*}$: the level differs from the original embedding (Friedman "
            rf"test over Original, 75\%, 50\% and 25\%, followed by Nemenyi, $\alpha = {ALPHA}$, "
            r"$\mathrm{CD} = 1.48$). $^{\dagger}$: Friedman test not significant for that method "
            r"and encoder, so no post-hoc test.}"
        ),
        r"\label{tab:vs-original}",
        r"\begin{tabular}{l" + "r" * cols + "}",
        r"\toprule",
        " & "
        + " & ".join(rf"\multicolumn{{3}}{{c}}{{{name}}}" for name in ENCODER.values())
        + r" \\",
        "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(ENCODER))),
        "Method & " + " & ".join([r"75\%", r"50\%", r"25\%"] * len(ENCODER)) + r" \\",
        r"\midrule",
    ]
    for method in METHODS:
        cells = []
        for encoder in ENCODER:
            sub = table[(table.method == method) & (table.encoder == encoder)].set_index("ratio")
            for level in LEVELS:
                row = sub.loc[level]
                mark = r"^{*}" if row.differs_nemenyi else ""
                if row.friedman_p >= ALPHA:
                    mark = r"^{\dagger}"
                value = round(row.delta_pp_mean, 2) + 0.0  # turns -0.00 into 0.00
                cells.append(f"${value:.2f}{mark}$")
        lines.append(f"{LABEL[method]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=None, help="results directory")
    args = parser.parse_args()
    results = args.results or load_config()["paths"]["results"]
    folds = pd.read_csv(results / "tables" / "fold_results.csv")
    table = compare(folds)
    write_csv(results / "rq1_compression" / "vs_original.csv", table)
    (results / "rq1_compression" / "vs_original.tex").write_text(latex(table))
    view = table.assign(cell=lambda t: t.delta_pp_mean.map("{:+.2f}".format)
                        + np.where(t.differs_nemenyi, "*", " "))  # fmt: skip
    print(view.pivot(index="method", columns=["encoder", "ratio"], values="cell")
          .loc[METHODS, list(ENCODER)].to_string())  # fmt: skip
    friedman = table.drop_duplicates(["encoder", "method"])
    print("\nFriedman p:\n", friedman.pivot(index="method", columns="encoder", values="friedman_p")
          .loc[METHODS].map("{:.1e}".format).to_string())  # fmt: skip
    agree = (table.differs_nemenyi == table.differs_wilcoxon_holm).mean()
    print(f"\nNemenyi and Wilcoxon-Holm agree on {agree:.0%} of the 63 cells")


if __name__ == "__main__":
    main()
