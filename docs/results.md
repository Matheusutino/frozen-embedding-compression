# Results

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
| `environment/`, `logs/` | hardware, software and logs |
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
