# Methodology

## Experimental protocol

1. **Outer folds.** Stratified 5-fold with `shuffle=True` and seed 42: 80% development, 20% test.
2. **Inner validation.** The development set is split, stratified, into 80% inner training and 20% validation, that is,
   64% / 16% / 20% of the dataset.
3. **Groups.** When examples share a source (ACL-ARC and ISEAR), both splits use `StratifiedGroupKFold`, and no group
   appears in more than one partition.
4. **Selection.** The reducer is fitted on the inner training set. The four values of C are evaluated on the same
   representation, and the highest validation Macro-F1 wins. Ties go to the smallest C.
5. **Evaluation.** The reducer and the classifier are refitted on the whole development set and evaluated once on the test fold.

Splits are computed once per dataset, stored in `results/splits/` and shared by every encoder, method and ratio. Every
partition of every fold contains all classes; the run fails otherwise.

**Leakage control.** The automated tests replace the test fold with noise and require that all data reaching a fit, and the
selected C, remain bit-identical for all eight methods.

## Encoders

| CLI name | Checkpoint | Dim. | Token limit | Pooling | Prompt |
|---|---|---:|---:|---|---|
| `granite_small_r2` | ibm-granite/granite-embedding-small-english-r2 | 384 | 8,192 | CLS | none |
| `gte_modernbert` | Alibaba-NLP/gte-modernbert-base | 768 | 8,192 | CLS | none |
| `embeddinggemma` | google/embeddinggemma-300m | 768 | 2,048 | as in the checkpoint | `task: classification \| query: ` |

Each checkpoint uses its own Sentence Transformers pipeline, with a pinned revision, float32 and L2 normalization. Text is
passed as published, and truncation is the encoder's own. Embeddings are extracted once per dataset × encoder pair and
reused in every experiment.

## Reducers

Each method is evaluated keeping 75%, 50% and 25% of the dimensions: 288, 192 and 96 for Granite; 576, 384 and 192 for the others.

| Method | Fixed configuration | Rationale |
|---|---|---|
| Random Feature Selection | uniform sampling without replacement | control for ANOVA |
| Gaussian Random Projection | scikit-learn defaults | data-independent projection |
| PCA | full SVD, no whitening | exact and deterministic solution |
| UMAP | `n_neighbors=15`, `min_dist=0.1`, `init=spectral`, cosine metric | library defaults; cosine is the encoders' similarity |
| ANOVA | `SelectKBest(f_classif)` | |
| PLS | `PLSRegression`, one-hot labels, `scale=False` | centers only, like PCA |
| Supervised UMAP | same as UMAP, plus the labels | both variants read the same configuration block |

No reducer hyperparameter was searched. UMAP sets `compatibility_layout=true`, which reproduces the algorithm of the 0.5.x
series, because version 0.6 introduced an alternative layout.

### Main comparisons

| Pair | What changes |
|---|---|
| Random Feature Selection vs. ANOVA | selection criterion: random or label-driven |
| PCA vs. PLS | **does not isolate the effect of labels**: PCA maximizes the variance of X, PLS the covariance between X and Y |
| UMAP vs. Supervised UMAP | only whether labels are provided |

## Classifier

L2 logistic regression (`lbfgs`, `max_iter=2000`, no class weights), C ∈ {0.01, 0.1, 1, 10}. Inputs are centered on the mean of
the fitting set, after reduction, for every method and for Original. Variance is not standardized.

## Time and storage

- **Threads.** Reducers and classifier use 1 thread, because seeded UMAP is sequential. On hybrid CPUs the process is
  restricted to the performance cores. Extraction uses 8 threads.
- **Compilation.** UMAP's Numba code is compiled before any measurement, for both neighbor search algorithms (exact below
  4,096 examples, approximate from there on).
- **Repetitions.** Fast transform and inference calls are repeated up to 5 times; the median is recorded.

| Column | Meaning |
|---|---|
| `reducer_fit_seconds` | fit on the development set, including the transformation of that set |
| `transform_seconds` | transformation of the test fold |
| `classifier_fit_seconds` | final training of the logistic regression |
| `classifier_predict_seconds` | inference on the test fold |
| `downstream_seconds` | transformation + inference on the test fold |
| `original_embedding_bytes`, `reduced_embedding_bytes` | float32 matrix of the whole dataset |
| `reducer_float32_bytes` | what is needed to transform new data |
| `reducer_pickle_bytes` | the complete fitted object |

For UMAP the last two are equal, because it needs the training data to transform.

Reduction happens after the encoder and **does not speed it up**. The possible gain is in storage and in the downstream step.
