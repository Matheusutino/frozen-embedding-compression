# Limitations and problems found

Read this before interpreting the numbers. Items 1 to 4 directly affect the comparison between methods.

## 1. The C grid constrains some methods more than others

The largest value in the grid, C = 10, was selected in 76% of the 3,300 evaluations (19 of the 22 pilot conditions). The embeddings have unit norm, and selection
methods discard part of it: with 25% of the dimensions the scale drops by half, which amounts to stronger regularization.
A diagnostic run **on the inner validation set only** (`scripts/diagnose_c_grid.py`) measured the gain from allowing C = 100 or 1,000:

| Banking77, Granite | 50% of dimensions | 25% of dimensions |
|---|---:|---:|
| Random Feature Selection | +2.2 pp | +3.4 pp |
| ANOVA | +2.1 pp | +3.1 pp |
| Gaussian Random Projection | +1.4 pp | +1.3 pp |
| PCA | +1.0 pp | +1.0 pp |

Original would also gain 1.4 pp. With GTE the effect is smaller (up to 1.6 pp), and on Climate Detection there is no consistent
pattern. Under the specified grid, part of the disadvantage of feature selection comes from regularization rather than from lost
information. The grid was kept; `C_at_grid_edge` flags folds at either end of the grid. Share by
method: [sensitivity_c_grid](../results/sensitivity_c_grid/README.md). Full table: `results/calibration/c_grid_diagnostic.csv`.

## 2. UMAP is sensitive to minimal numerical differences

Re-extracting the embeddings with a different number of threads changes their values by up to 3×10⁻⁷. That moved UMAP's Macro-F1
by up to 1.1 pp on one fold, enough to reverse the order of compression levels. Running the same pilot on a Kaggle Xeon, with
embeddings extracted there, moved it by up to 2.2 pp and changed the selected C from 0.1 to 10. Among the other 16 conditions only
PLS at 75% changed, by 0.5 pp. With the same embeddings on the same machine, results are identical.

Use a single embedding cache and a single machine type for the whole study, and do not interpret differences of about 2 pp
between UMAP conditions on a single fold.

The final study follows this rule. TREC first ran on an AMD EPYC and was rerun on the Xeon used by every other notebook; only the
Xeon run is included. Between the two, the fold-level Macro-F1 differed by up to 3.3 pp for UMAP, 2.0 pp for PLS and 0.7 pp even
for Original, since the embeddings themselves differ slightly between CPUs. Times on the AMD machine were 1.9 times shorter.

## 3. PLS exhausts the supervised signal when there are few classes

On Climate Detection, the covariance between components and labels falls to a millionth of its initial value after about 150
components (Granite) or 320 (GTE). Later directions are determined by rounding errors. The 50% and 75% levels of PLS may therefore
be nearly equivalent. There is no instability on the test fold.

On Banking77, the NIPALS algorithm reaches 500 iterations for some components. The warning is recorded in `reducer_warnings`.

## 4. Supervised UMAP creates a gap between training and test

Labels shape the training representation, but new examples are projected without them. The classifier learns on classes that are
better separated than those it will see at test time. This is a property of the method, not leakage.

## Other limitations

**Methods**
- UMAP is usually applied with few dimensions; here it produces 96 to 576, as the comparison requires.
- The random methods use a single seed. Variance due to the draw is not estimated.
- PCA vs. PLS does not isolate the effect of labels (see [Methodology](methodology.md)).

**Data**
- ACL-ARC loses 28% of its examples (1,941 → 1,397), because the same citing sentence appears once per cited paper. The numbers
  are not comparable with those published on the full dataset.
- ISEAR keeps about 17 non-answers, such as "None." and "Do not know.", which the protocol does not provide for removing.
- Near-duplicates, such as message templates in SMS Spam, are not removed and may fall into different partitions.
- The encoders may have seen some of these public datasets during training. This affects absolute values more than the comparison
  between reducers.

**Statistics and timing**
- With 10 datasets the tests have limited power. A method that shows no detected difference from Original, or from another
  method, has not been shown to be equivalent to it.
- The five folds share training data, so their standard deviation underestimates the real uncertainty.
- Times are comparable only on the same machine. Each record stores the CPU model in `cpu`.
- The `peak_ram_gb` of some Kaggle runs (about 25 GB) counts memory outside the notebook. The container's own peak,
  `container_peak_ram_gb`, never exceeded 7.2 GB.

**Encoders**
- Nomic Embed replaced EmbeddingGemma, which was in the original plan. EmbeddingGemma is gated and would have required a personal
  token on every remote notebook. Both were tried on one fold of Climate Detection first; no EmbeddingGemma result is included.
- Nomic was trained with up to 2,048 tokens, although the checkpoint accepts 8,192. Only 7 of the 2,124 BBC News texts exceed
  2,048; they are encoded in full, as the checkpoint does by default.
