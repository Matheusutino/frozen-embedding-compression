# RQ2: supervised against unsupervised methods

Each supervised method minus its unsupervised counterpart:

| Comparison | Level | Mean difference | Wins / losses | Wilcoxon p | Holm p |
|---|---|---:|---:|---:|---:|
| ANOVA − Random Feature Selection | 75% | +0.23 pp | 19 / 11 | 0.037 | 0.148 |
| | 50% | +0.56 pp | 22 / 8 | 0.004 | 0.031 |
| | 25% | +1.87 pp | 30 / 0 | 0.002 | 0.018 |
| Supervised UMAP − UMAP | 75% | +7.24 pp | 29 / 1 | 0.004 | 0.031 |
| | 50% | +7.24 pp | 29 / 1 | 0.004 | 0.031 |
| | 25% | +7.37 pp | 28 / 2 | 0.006 | 0.031 |
| PLS − PCA | 75% | −0.50 pp | 15 / 15 | 0.77 | 1.00 |
| | 50% | −0.29 pp | 19 / 11 | 0.70 | 1.00 |
| | 25% | +0.17 pp | 19 / 11 | 0.32 | 0.97 |

- Using labels helps ANOVA over random selection, more so at stronger compression, and Supervised UMAP over UMAP at every level.
- No difference is detected between PLS and PCA at any level.
- The benefit of labels therefore depends on the pair, and being supervised does not by itself place a method above PCA.

Average ranks of the seven methods (1 = best), with the 10 datasets as blocks:

| Level | PCA | PLS | ANOVA | Random FS | Gaussian RP | Sup. UMAP | UMAP |
|---|---:|---:|---:|---:|---:|---:|---:|
| 75% | 1.5 | 2.4 | 2.8 | 3.8 | 4.5 | 6.1 | 6.9 |
| 50% | 1.7 | 1.9 | 3.1 | 4.3 | 4.2 | 5.9 | 6.9 |
| 25% | 1.8 | 1.4 | 3.4 | 5.1 | 4.5 | 5.1 | 6.7 |

The Friedman test rejects equal ranks at every level (p < 0.001). With CD = 2.85, Nemenyi does not separate PCA, PLS and ANOVA
at any level. PCA and PLS are both separated from Random FS only at 25%, and from the two UMAP variants at every level.

**How the tests work.** The three encoders share the same datasets, so results are first averaged over encoders and each dataset
counts once. Using the 30 pairs as blocks would shrink the CD to 1.64 and overstate the evidence. Wins and losses do count the 30
pairs. Holm corrects over the nine pair × level tests; the pooled rows (`ratio = all`) are corrected separately. Nemenyi compares
all 21 pairs of methods, so it is less sensitive than the planned comparisons in the first table.

| File | Contents |
|---|---|
| `paired_supervised_vs_unsupervised.pdf`, `.csv` | difference in each dataset × encoder pair, with 95% bootstrap intervals over datasets |
| `critical_difference.pdf`, `.csv` | critical difference diagrams (Demšar, 2006), with the Friedman statistics |
| `rank_by_level.pdf` | the same ranks in one panel |
| `paired_comparisons.csv` | the first table, plus medians and the pooled comparison |
| `average_rank.csv` | descriptive ranks over the 30 dataset × encoder pairs; slightly different from the ranks above |
