# RQ1: cost of compression against the original embedding

Mean Macro-F1 change in percentage points, over the 30 dataset × encoder pairs:

| Method | 75% | 50% | 25% | Worst pair at 25% |
|---|---:|---:|---:|---:|
| PCA | −0.07 | −0.29 | −0.75 | −4.9 |
| PLS | −0.57 | −0.59 | −0.58 | −6.0 |
| ANOVA | −0.38 | −1.11 | −3.07 | −14.0 |
| Gaussian Random Projection | −0.96 | −1.63 | −4.06 | −15.5 |
| Random Feature Selection | −0.61 | −1.67 | −4.95 | −18.8 |
| Supervised UMAP | −5.43 | −5.35 | −5.39 | −18.4 |
| UMAP | −12.66 | −12.58 | −12.76 | −36.0 |

Levels that differ from the original embedding (Friedman, then Nemenyi, α = 0.05), tested separately for each encoder:

| Method | Granite | GTE | Nomic |
|---|---|---|---|
| PLS | none | none | none |
| PCA | 25% | 25% | none |
| ANOVA, Gaussian RP, Random FS | 50%, 25% | 50%, 25% | 25% |
| Supervised UMAP, UMAP | all | all | all |

- At 75%, no method other than the two UMAP variants differs from the original.
- PLS is the only method with no detected difference at 25% on all three encoders. Its losses concentrate in two datasets,
  ACL-ARC and Climate Detection, and are about the same at every level.
- The loss of both UMAP variants hardly depends on the level.

**How the test works.** For one encoder and one method, the blocks are the 10 datasets and the treatments are Original, 75%, 50%
and 25% (CD = 1.48). Wilcoxon with Holm correction agrees with Nemenyi in 90% of the 63 cells. No correction is applied across the
21 method × encoder tests. **No detected difference is not proof of equivalence**: 10 datasets only reveal consistent differences.

| File | Contents |
|---|---|
| `degradation_by_encoder.pdf`, `.csv` | change against the dimensions kept, with 95% bootstrap intervals over datasets |
| `vs_original.csv`, `.tex` | the tests above, also with Bonferroni-Dunn and Wilcoxon-Holm; LaTeX table for the paper |
| `compression.csv` | Macro-F1, accuracy and retention by method and level |
