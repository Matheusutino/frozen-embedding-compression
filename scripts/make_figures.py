"""Figures for the paper, as vector PDFs, from the versioned result tables.

    uv run --group figures python scripts/make_figures.py [--out results]

Every figure reads results/tables/fold_results.csv (one row per condition and fold). Each method
has its own color and marker, except UMAP and Supervised UMAP, which share a color. Supervised
methods use a solid line and a filled marker, unsupervised ones a dashed line and a hollow marker,
so the figures also read in grayscale and for color-blind readers. Each figure goes to the
folder of its research question, next to a CSV with the statistics it draws, if any.
"""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.stats import friedmanchisquare, wilcoxon

from frozen_embedding_compression.config import load_config

SEED = 42
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# Five hues and a gray. Every pair passes the color-blind and normal-vision separation checks;
# markers and line styles add a second cue for print.
BLUE, ORANGE, AQUA, MAGENTA, VIOLET, GRAY = (
    "#257de0", "#f47230", "#00b894", "#c2307d", "#5b3fa8", "#666666"
)  # fmt: skip
# method: (label, color, supervised, marker)
STYLE = {
    "anova": ("ANOVA", BLUE, True, "o"),
    "random_selection": ("Random FS", ORANGE, False, "v"),
    "pls": ("PLS", MAGENTA, True, "s"),
    "pca": ("PCA", VIOLET, False, "D"),
    "supervised_umap": ("Sup. UMAP", AQUA, True, "^"),
    "umap": ("UMAP", AQUA, False, "^"),
    "gaussian_rp": ("Gaussian RP", GRAY, False, "h"),
}
METHODS = list(STYLE)
PAIRS = [("anova", "random_selection"), ("pls", "pca"), ("supervised_umap", "umap")]
RATIOS = [0.75, 0.5, 0.25]
ENCODER_LABEL = {
    "granite_small_r2": "Granite Small R2 (384-d)",
    "gte_modernbert": "GTE ModernBERT (768-d)",
    "nomic_embed_v1_5": "Nomic Embed v1.5 (768-d)",
}
DATASET_LABEL = {
    "climate_detection": "Climate Detection",
    "acl_arc": "ACL-ARC",
    "bbc_news": "BBC News",
    "tweet_eval_irony": "TweetEval Irony",
    "amazon_counterfactual": "Amazon Counterfactual",
    "financial_phrasebank": "Financial PhraseBank",
    "sms_spam": "SMS Spam",
    "trec": "TREC",
    "isear": "ISEAR",
    "banking77": "Banking77",
}
FOLDER = {
    "degradation_by_encoder": "rq1_compression",
    "paired_supervised_vs_unsupervised": "rq2_supervision",
    "critical_difference": "rq2_supervision",
    "rank_by_level": "rq2_supervision",
    "heatmap_datasets_25": "rq3_datasets_encoders",
    "degradation_by_dataset": "rq3_datasets_encoders",
    "tradeoff_fit_time": "rq4_cost",
    "time_by_level": "rq4_cost",
    "c_grid_edge": "sensitivity_c_grid",
}
SINGLE, DOUBLE = 3.35, 7.0  # column widths in inches


def setup():
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIX Two Text", "STIXGeneral", "STIX", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.6,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "pdf.fonttype": 42,  # embed TrueType fonts, as publishers require
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def line_kw(method):
    label, color, supervised, marker = STYLE[method]
    return {
        "color": color,
        "linestyle": "-" if supervised else (":" if method == "gaussian_rp" else "--"),
        "linewidth": 1.4,
        "marker": marker,
        "markersize": 4,
        "markerfacecolor": color if supervised else "white",
        "markeredgecolor": color,
        "markeredgewidth": 1.0,
        "label": label,
    }


def handles(methods=METHODS):
    return [Line2D([], [], **line_kw(m)) for m in methods]


def legend_below(fig, items, ncol, gap=0.0):
    """Shared legend under the panels; call after the layout is final."""
    fig.legend(handles=items, loc="upper center", bbox_to_anchor=(0.5, gap), ncol=ncol,
               handlelength=2.6, columnspacing=1.4)  # fmt: skip


def bootstrap_ci(values, reps=5000, level=0.95):
    """Percentile interval of the mean, resampling the given units (datasets)."""
    rng = np.random.default_rng(SEED)
    values = np.asarray(values)
    means = rng.choice(values, (reps, len(values))).mean(axis=1)
    return np.quantile(means, [(1 - level) / 2, (1 + level) / 2])


def save(fig, out, name):
    folder = out / FOLDER[name]
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.pdf")
    plt.close(fig)


def kept(ratio):
    return f"{round(100 * ratio)}%"


# ---------------------------------------------------------------- data


def load(results):
    folds = pd.read_csv(results / "tables" / "fold_results.csv")
    # Mean over the five folds: one value per dataset x encoder x method x ratio.
    cell = (
        folds.groupby(["dataset", "encoder", "method", "ratio"], sort=False)
        .agg(
            delta=("delta_macro_f1_pp", "mean"),
            f1=("macro_f1", "mean"),
            fit=("reducer_fit_seconds", "mean"),
            n_classes=("n_classes", "first"),
        )
        .reset_index()
    )
    return folds, cell


# ---------------------------------------------------------------- figures


def fig_degradation(cell, out, stats):
    """Mean Macro-F1 change against the kept dimensions, one panel per encoder."""
    encoders = list(ENCODER_LABEL)
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.35), sharey=True)
    x = [1.0, *RATIOS]
    for ax, encoder in zip(axes, encoders, strict=True):
        ax.axhline(0, color=AXIS, linewidth=0.8, zorder=1)
        for method in METHODS:
            sub = cell[(cell.encoder == encoder) & (cell.method == method)]
            means, lows, highs = [0.0], [0.0], [0.0]
            for ratio in RATIOS:
                values = sub[sub.ratio == ratio].delta
                low, high = bootstrap_ci(values)
                means.append(values.mean())
                lows.append(low)
                highs.append(high)
                stats.append(
                    {
                        "figure": "degradation_by_encoder",
                        "encoder": encoder,
                        "method": method,
                        "ratio": ratio,
                        "mean_delta_pp": values.mean(),
                        "ci_low": low,
                        "ci_high": high,
                        "n": len(values),
                    }
                )
            color = STYLE[method][1]
            ax.fill_between(x, lows, highs, color=color, alpha=0.08, linewidth=0, zorder=2)
            ax.plot(x, means, zorder=3, **line_kw(method))
        ax.set_title(ENCODER_LABEL[encoder], loc="left", color=INK)
        ax.set_xlim(1.03, 0.22)
        ax.set_xticks(x, ["100%", *map(kept, RATIOS)])
        ax.set_xlabel("Dimensions kept")
    axes[0].set_ylabel("Macro-F1 change vs. original (pp)")
    fig.tight_layout(w_pad=1.2)
    legend_below(fig, handles(), ncol=7)
    save(fig, out, "degradation_by_encoder")


def fig_paired(cell, out, stats):
    """Supervised minus unsupervised counterpart, per dataset x encoder, at each level."""
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.3), sharey=False)
    rng = np.random.default_rng(SEED)
    wide = cell.pivot_table(index=["dataset", "encoder", "ratio"], columns="method", values="delta")
    for ax, (sup, uns) in zip(axes, PAIRS, strict=True):
        color = STYLE[sup][1]
        diff = (wide[sup] - wide[uns]).rename("diff").reset_index()
        ax.axhline(0, color=AXIS, linewidth=0.8, zorder=1)
        for i, ratio in enumerate(RATIOS):
            d = diff[diff.ratio == ratio]
            jitter = rng.uniform(-0.17, 0.17, len(d))
            ax.scatter(i + jitter, d["diff"], s=9, color=color, alpha=0.45, linewidth=0, zorder=2)
            per_dataset = d.groupby("dataset")["diff"].mean()
            low, high = bootstrap_ci(per_dataset)
            mean = d["diff"].mean()
            ax.plot([i - 0.28, i + 0.28], [mean, mean], color=INK, linewidth=1.4, zorder=4)
            ax.plot([i, i], [low, high], color=INK, linewidth=1.0, zorder=4)
            p = wilcoxon(per_dataset).pvalue if (per_dataset != 0).any() else np.nan
            wins, losses = int((d["diff"] > 0).sum()), int((d["diff"] < 0).sum())
            stats.append(
                {
                    "figure": "paired_supervised_vs_unsupervised",
                    "supervised": sup,
                    "unsupervised": uns,
                    "ratio": ratio,
                    "mean_diff_pp": mean,
                    "ci_low": low,
                    "ci_high": high,
                    "wins": wins,
                    "losses": losses,
                    "wilcoxon_p_datasets": p,
                    "n": len(d),
                }
            )
            ax.annotate(f"{wins}/{len(d)}", (i, 1.0), xycoords=("data", "axes fraction"),
                        ha="center", va="bottom", fontsize=6.5, color=INK2)  # fmt: skip
        ax.set_xticks(range(3), [kept(r) for r in RATIOS])
        ax.set_xlim(-0.55, 2.55)
        ax.set_xlabel("Dimensions kept")
        ax.set_title(f"{STYLE[sup][0]} − {STYLE[uns][0]}", loc="left", color=INK, pad=11)
    axes[0].set_ylabel("Macro-F1 difference (pp)")
    fig.text(0.5, -0.07, "Dots: dataset × encoder pairs (mean of 5 folds). Bar: mean with 95% "
             "bootstrap interval over datasets. Above each level: wins / pairs.",
             ha="center", fontsize=6.5, color=INK2)  # fmt: skip
    fig.tight_layout(w_pad=1.8)
    save(fig, out, "paired_supervised_vs_unsupervised")


def fig_heatmap(cell, out):
    """Macro-F1 change at 25% of the dimensions, dataset x method, mean over encoders."""
    data = cell[cell.ratio == 0.25].groupby(["dataset", "method"]).delta.mean().unstack()
    classes = cell.groupby("dataset").n_classes.first()
    order = classes.sort_values(kind="stable").index
    columns = ["pca", "pls", "anova", "gaussian_rp", "random_selection", "supervised_umap", "umap"]
    data = data.loc[order, columns]
    # Diverging: red for losses, gray at zero, blue for gains; clipped symmetric scale.
    cmap = LinearSegmentedColormap.from_list(
        "div", ["#b8262b", "#ec4647", "#f6b9b8", "#efefef", "#9dc8f7", "#257de0", "#1757ac"]
    )
    limit = 15
    fig, ax = plt.subplots(figsize=(SINGLE + 0.4, 3.1))
    image = ax.imshow(data.clip(-limit, limit), cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
    for (i, j), value in np.ndenumerate(data.to_numpy()):
        dark = abs(value) > 9
        ax.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=6.3,
                color="white" if dark else INK)  # fmt: skip
    ax.set_xticks(range(len(columns)), [STYLE[m][0] for m in columns], rotation=35, ha="right")
    ax.set_yticks(
        range(len(order)), [f"{DATASET_LABEL[d]} ({classes[d]})" for d in order], fontsize=7
    )
    ax.grid(False)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(columns)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(order)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    bar = fig.colorbar(image, ax=ax, fraction=0.05, pad=0.03, extend="min")
    bar.set_label("Macro-F1 change at 25% kept (pp)", fontsize=7)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=6.5, length=2)
    ax.set_title("Datasets ordered by number of classes", loc="left", fontsize=7.5, color=INK2)
    save(fig, out, "heatmap_datasets_25")


def nemenyi(cell, ratio):
    """Average ranks (1 = best), Friedman test and Nemenyi CD.

    Blocks are the datasets, with the Macro-F1 change averaged over the encoders. The dataset x
    encoder pairs are not independent: using them as blocks would shrink the CD artificially.
    """
    q_alpha = 2.949  # Nemenyi, alpha = 0.05, k = 7 (Demsar, 2006)
    wide = cell[cell.ratio == ratio].pivot_table(index="dataset", columns="method", values="delta")
    wide = wide[METHODS].round(10)  # ties must not be broken by floating-point noise
    k, n = len(METHODS), len(wide)
    ranks = wide.rank(axis=1, ascending=False).mean().sort_values()
    chi2, p = friedmanchisquare(*[wide[m] for m in METHODS])
    return ranks, q_alpha * np.sqrt(k * (k + 1) / (6 * n)), chi2, p, n


def cliques(ranks, cd):
    """Maximal groups of methods whose rank span is below the CD (not significantly different)."""
    items, groups = list(ranks.items()), []
    for a in range(len(items)):
        b = max(t for t in range(a, len(items)) if items[t][1] - items[a][1] < cd)
        if b > a and not any(x <= a and b <= y for x, y in groups):
            groups.append((a, b))
    return [(items[a][1], items[b][1]) for a, b in groups]


def fig_critical_difference(cell, out, stats):
    """Classic critical difference diagrams (Demsar, 2006), one per compression level.

    Methods joined by a bar do not differ (Nemenyi, alpha = 0.05). Blocks are the 10
    datasets (see `nemenyi`).
    """
    k = len(METHODS)
    fig, axes = plt.subplots(3, 1, figsize=(SINGLE + 0.15, 4.0))
    for letter, ax, ratio in zip("abc", axes, RATIOS, strict=True):
        ranks, cd, chi2, p, n = nemenyi(cell, ratio)
        stats.append({"figure": "critical_difference", "ratio": ratio, "n_blocks": n,
                      "friedman_chi2": chi2, "friedman_p": p, "nemenyi_cd": cd,
                      **{f"rank_{m}": r for m, r in ranks.items()}})  # fmt: skip
        groups = cliques(ranks, cd)
        clique_y = [0.30 + 0.20 * i for i in range(len(groups))]
        first_label = (clique_y[-1] if clique_y else 0.2) + 0.42
        rows = (len(ranks) + 1) // 2
        bottom = first_label + 0.40 * (rows - 1) + 0.25

        ax.set_xlim(-0.6, k + 1.6)
        ax.set_ylim(bottom, -1.05)
        ax.axis("off")
        # Axis with ticks and labels above it.
        ax.plot([1, k], [0, 0], color=INK, linewidth=0.9, solid_capstyle="butt")
        for tick in range(1, k + 1):
            ax.plot([tick, tick], [0, -0.13], color=INK, linewidth=0.9)
            ax.text(tick, -0.2, str(tick), ha="center", va="bottom", fontsize=8)
        # CD bar on the same scale, right above the axis on the worst-rank side.
        ax.plot([k - cd, k], [-0.78, -0.78], color=INK, linewidth=1.0)
        for end in (k - cd, k):
            ax.plot([end, end], [-0.86, -0.70], color=INK, linewidth=1.0)
        ax.text(k - cd - 0.1, -0.78, f"CD = {cd:.2f}", ha="right", va="center", fontsize=7.5)
        ax.text(-0.55, -0.78, f"({letter}) {kept(ratio)} retained", ha="left", va="center",
                fontsize=8.5, fontweight="bold")  # fmt: skip
        # Cliques: thin dark bars right below the axis, one row each.
        for y, (lo, hi) in zip(clique_y, groups, strict=True):
            ax.plot([lo - 0.05, hi + 0.05], [y, y], color="#3d3d3d", linewidth=2.0,
                    solid_capstyle="round")  # fmt: skip
        # Labels: best half on the left, worst half on the right, short elbows.
        items = list(ranks.items())
        for i, (method, rank) in enumerate(items):
            left = i < rows
            row = i if left else len(items) - 1 - i
            y = first_label + 0.40 * row
            x_end = 0.75 if left else k + 0.25
            ax.plot([rank, rank, x_end], [0, y, y], color=INK2, linewidth=0.55)
            ax.text(x_end + (-0.07 if left else 0.07), y, f"{STYLE[method][0]}  {rank:.2f}"
                    if not left else f"{rank:.2f}  {STYLE[method][0]}",
                    ha="right" if left else "left", va="center", fontsize=8)  # fmt: skip
    fig.subplots_adjust(hspace=0.08, left=0, right=1, top=1, bottom=0)
    save(fig, out, "critical_difference")


def fig_rank_by_level(cell, out):
    """One panel: average rank of each method at each compression level, with Nemenyi cliques."""
    k = len(METHODS)
    fig, ax = plt.subplots(figsize=(SINGLE + 0.15, 2.4))
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    rows = {}
    for y, ratio in enumerate(RATIOS):
        ranks, cd, _, _p, _ = nemenyi(cell, ratio)
        rows[ratio] = ranks
        # Cliques as gray bands just under the row, stacked when they overlap.
        for level, (lo, hi) in enumerate(cliques(ranks, cd)):
            band = y + 0.2 + 0.07 * level
            ax.plot([lo - 0.06, hi + 0.06], [band, band], color="#c4c4c4", linewidth=2.2,
                    solid_capstyle="round", zorder=1)  # fmt: skip
    for method in METHODS:
        xs = [rows[r][method] for r in RATIOS]
        label, color, supervised, marker = STYLE[method]
        ax.plot(xs, range(3), color=color, linewidth=0.9, alpha=0.45, zorder=2)
        ax.plot(xs, range(3), linestyle="none", marker=marker, markersize=6, color=color,
                markeredgewidth=1.1, markerfacecolor=color if supervised else "white",
                zorder=3, label=label)  # fmt: skip
    ax.set_yticks(range(3), [f"{kept(r)} retained" for r in RATIOS])
    ax.set_ylim(2.55, -0.65)
    ax.set_xlim(1, k)
    ax.set_xticks(range(1, k + 1))
    ax.set_xlabel("Average rank (1 = best)")
    ax.tick_params(axis="y", length=0, labelsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.spines["left"].set_visible(False)
    ax.plot([k - cd, k], [-0.45, -0.45], color=INK, linewidth=1.0, clip_on=False)
    for end in (k - cd, k):
        ax.plot([end, end], [-0.52, -0.38], color=INK, linewidth=1.0, clip_on=False)
    ax.text(k - cd - 0.08, -0.45, f"CD = {cd:.2f}", ha="right", va="center", fontsize=7.5)
    fig.tight_layout()
    legend_below(fig, handles(), ncol=4)
    fig.text(0.5, -0.2, "Gray bars: groups not significantly different (Nemenyi, α = 0.05, "
             "10 datasets, mean over encoders).", ha="center", va="top", fontsize=6.8,
             color=INK2)  # fmt: skip
    save(fig, out, "rank_by_level")


def fig_time_by_level(folds, out):
    """Time per fold against the dimensions kept: reducer fitting, whole condition, relative."""
    mean = folds.groupby(["method", "ratio"])[["reducer_fit_seconds", "condition_seconds"]].mean()
    original = mean.loc[("original", 1.0), "condition_seconds"]
    panels = [
        ("reducer_fit_seconds", "Reducer fitting"),
        ("condition_seconds", "Whole condition"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.5))
    for ax, (column, title) in zip(axes[:2], panels, strict=True):
        ax.grid(True, axis="y", which="major")
        for method in METHODS:
            values = mean.loc[method, column].reindex(RATIOS)
            ax.plot(RATIOS, values, **line_kw(method))
        if column == "condition_seconds":
            ax.axhline(original, color=INK, linewidth=0.8, linestyle="-.", zorder=1)
        ax.set_yscale("log")
        ax.set_xlim(0.8, 0.2)
        ax.set_xticks(RATIOS, [kept(r) for r in RATIOS])
        ax.set_xlabel("Dimensions kept")
        ax.set_title(title, loc="left", color=INK)
    # Relative to 75% kept, linear scale: how much each compression level saves.
    ax = axes[2]
    ax.axhline(100, color=AXIS, linewidth=0.8, zorder=1)
    for method in METHODS:
        values = mean.loc[method, "condition_seconds"].reindex(RATIOS)
        ax.plot(RATIOS, 100 * values / values.loc[0.75], **line_kw(method))
    ax.set_ylim(0, 110)
    ax.set_xlim(0.8, 0.2)
    ax.set_xticks(RATIOS, [kept(r) for r in RATIOS])
    ax.set_xlabel("Dimensions kept")
    ax.set_ylabel("% of the time at 75% kept")
    ax.set_title("Whole condition, relative to 75%", loc="left", color=INK)
    axes[0].set_ylabel("Seconds per fold (log scale)")
    fig.tight_layout(w_pad=2.0)
    base = Line2D([], [], color=INK, linewidth=0.8, linestyle="-.",
                  label=f"Original, all dims ({original:.1f} s)")  # fmt: skip
    legend_below(fig, [*handles(), base], ncol=8)
    fig.text(0.5, -0.11, "Mean over the 30 dataset × encoder pairs and 5 folds, on one CPU type "
             "(Intel Xeon 2.20 GHz, 1 thread). Whole condition: reducer fitting, C search, final "
             "classifier and prediction.", ha="center", va="top", fontsize=6.5,
             color=INK2)  # fmt: skip
    save(fig, out, "time_by_level")


def fig_tradeoff(cell, out):
    """Quality against reducer fitting time; Pareto frontier over method x level."""
    summary = (
        cell[cell.method != "original"]
        .groupby(["method", "ratio"])
        .agg(delta=("delta", "mean"), fit=("fit", "mean"))
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(SINGLE, 2.6))
    ax.grid(True, axis="both")
    ax.axhline(0, color=AXIS, linewidth=0.8)
    points = summary.sort_values("fit")
    front, best = [], -np.inf
    for row in points.itertuples():
        if row.delta > best:
            front.append((row.fit, row.delta))
            best = row.delta
    fx, fy = zip(*front, strict=True)
    ax.step([*fx, 400], [*fy, fy[-1]], where="post", color=INK2, linewidth=0.8, zorder=1,
            label="Pareto frontier")  # fmt: skip
    for method in METHODS:
        sub = summary[summary.method == method].sort_values("ratio", ascending=False)
        kw = line_kw(method) | {"linewidth": 0.9, "markersize": 4.5}
        ax.plot(sub.fit, sub.delta, zorder=3, **kw)
    ax.set_xscale("log")
    ax.set_xlim(0.003, 400)
    ax.set_xlabel("Reducer fitting time (s, log scale, mean per fold)")
    ax.set_ylabel("Mean Macro-F1 change (pp)")
    ax.set_title("Markers: 75%, 50% and 25% kept, joined per method", loc="left", fontsize=7,
                 color=INK2)  # fmt: skip
    fig.tight_layout()
    pareto = Line2D([], [], color=INK2, linewidth=0.8, label="Pareto frontier")
    legend_below(fig, [*handles(), pareto], ncol=4)
    save(fig, out, "tradeoff_fit_time")


def fig_per_dataset(cell, out):
    """Small multiples: change against kept dimensions for every dataset, mean over encoders."""
    data = cell.groupby(["dataset", "method", "ratio"]).delta.mean().reset_index()
    classes = cell.groupby("dataset").n_classes.first().sort_values(kind="stable")
    fig, axes = plt.subplots(2, 5, figsize=(DOUBLE, 3.6), sharex=True)
    x = [1.0, *RATIOS]
    for ax, dataset in zip(axes.flat, classes.index, strict=True):
        ax.axhline(0, color=AXIS, linewidth=0.8)
        for method in METHODS:
            sub = data[(data.dataset == dataset) & (data.method == method)].set_index("ratio")
            kw = line_kw(method) | {"markersize": 2.8, "linewidth": 1.1}
            ax.plot(x, [0, *sub.delta.loc[RATIOS]], **kw)
        ax.set_title(f"{DATASET_LABEL[dataset]} ({classes[dataset]} cl.)", loc="left",
                     fontsize=7.2)  # fmt: skip
        ax.set_xlim(1.05, 0.2)
        ax.set_xticks(x, ["100", "75", "50", "25"])
    for ax in axes[1]:
        ax.set_xlabel("% kept")
    for ax in axes[:, 0]:
        ax.set_ylabel("Δ Macro-F1 (pp)")
    fig.tight_layout(h_pad=1.0, w_pad=0.6)
    legend_below(fig, handles(), ncol=7)
    save(fig, out, "degradation_by_dataset")


def fig_c_edge(folds, out):
    """Share of folds whose selected C is the largest in the grid, method x level."""
    largest = folds.selected_C == folds.selected_C.max()
    share = 100 * largest.groupby([folds.method, folds.ratio]).mean().unstack()
    rows = ["original", *METHODS]
    share = share.reindex(rows)[[1.0, *RATIOS]]
    cmap = LinearSegmentedColormap.from_list("seq", ["#f4f9ff", "#9dc8f7", "#257de0", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(SINGLE, 2.5))
    image = ax.imshow(share, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for (i, j), value in np.ndenumerate(share.to_numpy()):
        if not np.isnan(value):
            ax.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=6.5,
                    color="white" if value > 60 else INK)  # fmt: skip
    ax.set_xticks(range(4), ["100%", *map(kept, RATIOS)])
    ax.set_yticks(range(len(rows)), ["Original", *[STYLE[m][0] for m in METHODS]])
    ax.grid(False)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 4), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    ax.set_xlabel("Dimensions kept")
    bar = fig.colorbar(image, ax=ax, fraction=0.05, pad=0.03)
    bar.set_label("Folds selecting C = 10 (%)", fontsize=7)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=6.5, length=2)
    save(fig, out, "c_grid_edge")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=None, help="results directory")
    parser.add_argument("--out", type=Path, default=None, help="default: the results directory")
    args = parser.parse_args()
    results = args.results or load_config()["paths"]["results"]
    out = args.out or results
    setup()
    folds, cell = load(results)
    expected = 10 * 3 * 22 * 5
    if len(folds) != expected:
        print(f"warning: {len(folds)} fold results, expected {expected} for the full study")
    stats = []
    fig_degradation(cell, out, stats)
    fig_paired(cell, out, stats)
    fig_heatmap(cell, out)
    fig_critical_difference(cell, out, stats)
    fig_rank_by_level(cell, out)
    fig_tradeoff(cell, out)
    fig_per_dataset(cell, out)
    fig_c_edge(folds, out)
    fig_time_by_level(folds, out)
    for name, rows in pd.DataFrame(stats).groupby("figure"):
        table = rows.drop(columns="figure").dropna(axis=1, how="all")
        table.to_csv(out / FOLDER[name] / f"{name}.csv", index=False)
    for name, folder in FOLDER.items():
        print(out / folder / f"{name}.pdf")


if __name__ == "__main__":
    main()
