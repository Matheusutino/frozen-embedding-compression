# Results

The analysis is in [results/](../results/README.md), one folder per research question, each with its figures, tables and reading.
This page gives the summary and the definitions.

## Main findings

All 3,300 evaluations: 10 datasets × 3 encoders × 22 conditions × 5 folds. Every notebook ran on the same CPU type, an Intel Xeon
at 2.20 GHz with 4 logical CPUs (`results/environment/kaggle_runs.csv`). Each dataset × encoder pair ran entirely on one machine.

- **[RQ1, compression](../results/rq1_compression/README.md).** PCA loses 0.07, 0.29 and 0.75 pp of Macro-F1 on average at 75%,
  50% and 25% of the dimensions; PLS loses about 0.6 pp at every level. PLS is the only method with no detected difference from
  the original embedding at 25% on all three encoders. Both UMAP variants differ at every level.
- **[RQ2, supervision](../results/rq2_supervision/README.md).** Labels help ANOVA over random selection at 50% and 25%, and
  Supervised UMAP over UMAP at every level. No difference is detected between PLS and PCA.
- **[RQ3, datasets and encoders](../results/rq3_datasets_encoders/README.md).** PCA, ANOVA and the random methods lose the most on
  Granite, which has half the dimensions, and the least on Nomic. TREC is the most sensitive dataset for most methods.
- **[RQ4, cost](../results/rq4_cost/README.md).** PCA fits in 0.4 s, PLS and both UMAP variants in 32 to 115 s depending on the
  level. UMAP also needs about 6 s to transform 1,000 new texts.

Read [Limitations](limitations.md) before drawing conclusions, in particular the [C grid](../results/sensitivity_c_grid/README.md).

## Metrics

| Metric | Definition |
|---|---|
| Macro-F1 | unweighted mean of the F1 of all classes |
| Delta | `100 × (F1_reduced − F1_original)`, in percentage points |
| Retention | `100 × F1_reduced / F1_original` |
| Average Rank | mean position of the 7 reducers by Macro-F1 in each dataset × encoder × ratio block (1 = best) |

Delta and Retention are computed fold by fold, against Original on the same fold, and then summarized. The standard deviation is
the sample one (`ddof=1`) over the five folds. Ranks skip blocks in which any method is missing.

## Statistical tests

| Question | Test | Blocks |
|---|---|---|
| Does a level differ from Original? | Friedman over Original, 75%, 50% and 25%, then Nemenyi; one test per method and encoder | 10 datasets |
| Does the supervised method beat its counterpart? | Wilcoxon signed-rank with Holm correction | 10 datasets, mean over encoders |
| How do the seven methods rank? | Friedman, then Nemenyi; one test per level | 10 datasets, mean over encoders |

The dataset is always the block, because the encoders share the same data and their results are not independent. All tests use
α = 0.05. With 10 datasets their power is limited, and no detected difference is not evidence of equivalence.
