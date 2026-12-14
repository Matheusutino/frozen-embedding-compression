# Results

## Main findings

All 3,300 evaluations: 10 datasets × 3 encoders × 22 conditions × 5 folds. Every notebook ran on the same CPU type, an Intel Xeon
at 2.20 GHz with 4 logical CPUs (`results/environment/kaggle_runs.csv`). Each dataset × encoder pair ran entirely on one machine.

**RQ1.** Mean Macro-F1 change against Original, in percentage points, over the 30 dataset × encoder pairs:

| Method | 75% | 50% | 25% | Worst pair at 25% |
|---|---:|---:|---:|---:|
| PCA | −0.07 | −0.29 | −0.75 | −4.9 |
| PLS | −0.57 | −0.59 | −0.58 | −6.0 |
| ANOVA | −0.38 | −1.11 | −3.07 | −13.8 |
| Gaussian Random Projection | −0.96 | −1.63 | −4.06 | −15.5 |
| Random Feature Selection | −0.61 | −1.67 | −4.95 | −19.1 |
| Supervised UMAP | −5.43 | −5.35 | −5.39 | −18.4 |
| UMAP | −12.66 | −12.58 | −12.76 | −36.7 |

**RQ2.** Supervised method minus its unsupervised counterpart, over 90 dataset × encoder × ratio blocks:

| Comparison | Mean difference | Wins / losses | Wilcoxon p (10 datasets) |
|---|---:|---:|---:|
| ANOVA − Random Feature Selection | +0.89 pp | 71 / 19 | 0.002 |
| Supervised UMAP − UMAP | +7.28 pp | 86 / 4 | 0.004 |
| PLS − PCA | −0.21 pp | 53 / 37 | 0.49 |

Average ranks (1 = best): PCA 1.82, PLS 2.09, ANOVA 3.21, Random Feature Selection 4.20, Gaussian Random Projection 4.26,
Supervised UMAP 5.58, UMAP 6.84. The advantage of ANOVA grows with compression (+1.9 pp at 25%, 30 wins out of 30).

**RQ3.** Granite, with 384 dimensions, loses the most; Nomic the least. TREC and ACL-ARC are the most sensitive datasets.

**RQ4.** PLS, UMAP and Supervised UMAP take 54 to 69 s on average to fit; PCA, ANOVA and the random methods under 0.5 s.

Read [Limitations](limitations.md) before drawing conclusions, in particular the C grid. The local pilot that validated the
pipeline is kept in `results/pilot/` and is not part of these results.

## Figures

`uv run --group figures python scripts/make_figures.py` writes vector PDFs to `results/figures/`, with the numbers behind them in
`figure_stats.csv`. Each method has its own color and marker, except UMAP and Supervised UMAP, which share a color. Supervised
methods use a solid line and a filled marker, unsupervised ones a dashed line and a hollow marker.

| File | What it shows |
|---|---|
| `degradation_by_encoder.pdf` | RQ1: Macro-F1 change against the dimensions kept, one panel per encoder, 95% bootstrap bands over datasets |
| `paired_supervised_vs_unsupervised.pdf` | RQ2: supervised minus unsupervised counterpart for each dataset × encoder pair, with wins |
| `critical_difference.pdf` | RQ2: classic critical difference diagram (Demšar, 2006), one per compression level |
| `rank_by_level.pdf` | RQ2: the same ranks in one panel, showing how each method moves between levels |
| `heatmap_datasets_25.pdf` | RQ3: change at 25% kept for each dataset and method, datasets ordered by number of classes |
| `degradation_by_dataset.pdf` | RQ3: one small panel per dataset |
| `tradeoff_fit_time.pdf` | RQ4: quality against reducer fitting time, with the Pareto frontier |
| `time_by_level.pdf` | RQ4: time per fold at 75%, 50% and 25% kept: reducer fitting, whole condition, and relative to 75% |
| `c_grid_edge.pdf` | limitation: share of folds selecting the largest C, by method and level |

The critical difference diagram uses the 30 dataset × encoder pairs as blocks. They share datasets, so the test is optimistic:
read it as an ordering with rough uncertainty, not as a formal result.

## Metrics

| Metric | Definition |
|---|---|
| Macro-F1 | unweighted mean of the F1 of all classes |
| Delta | `100 × (F1_reduced − F1_original)`, in percentage points |
| Retention | `100 × F1_reduced / F1_original` |
| Average Rank | mean position of the 7 reducers by Macro-F1 in each dataset × encoder × ratio block (1 = best) |

Delta and Retention are computed fold by fold, against Original on the same fold, and then summarized. The standard deviation is
the sample one (`ddof=1`) over the five folds. Ranks skip blocks in which any method is missing.

## Files in `results/`

| Path | Contents |
|---|---|
| `datasets/` | statistics, classes, conflicts, sources, tokens and partitions |
| `splits/` | role of each example in each fold |
| `raw/` | one directory per condition: metrics, C search and predictions |
| `tables/fold_results.csv` | one row per condition and fold |
| `tables/summary.csv` | mean and standard deviation over folds |
| `tables/c_search.csv` | validation Macro-F1 of each C |
| `tables/predictions.parquet` | individual predictions |
| `models/` | dimensionality, parameters, revision and extraction time |
| `environment/kaggle_runs.csv` | notebook, commit, CPU, duration and memory of every Kaggle run |
| `pilot/` | tables and environment of the local pilot; **not part of the results** |
| `calibration/` | extra measurements for the cost estimate; **not part of the results** |

## Research questions

| Question | Table in `tables/` |
|---|---|
| RQ1: what is the impact of the compression levels? | `rq1_compression.csv` |
| RQ2: do supervised methods preserve more information? | `rq2_paired_comparisons.csv`, `average_rank.csv` |
| RQ3: how do results vary? | `rq3_by_dataset.csv`, `rq3_by_encoder.csv` |
| RQ4: what is the trade-off with efficiency? | `rq4_tradeoff.csv`, with the Pareto frontiers |

RQ2 reports mean and median differences, wins, ties and losses, and a Wilcoxon test. The test uses one observation per dataset
(averaged over encoders), because the encoders share the same data. With 10 datasets its power is limited. P-values are not
corrected for multiple comparisons.

`raw/`, `logs/` and `predictions.parquet` are not versioned.
