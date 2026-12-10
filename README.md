# Compressing Frozen Text Embeddings: A Comparative Study of Supervised and Unsupervised Methods

A benchmark of supervised and unsupervised dimensionality reduction applied to frozen text embeddings. The central
question: does using the labels during reduction better preserve discriminative information when embeddings are
compressed to 75%, 50% or 25% of their dimensions?

| | |
|---|---|
| Datasets | 10 English text classification datasets, from 2 to 77 classes |
| Encoders | Granite Embedding Small R2, GTE ModernBERT Base, EmbeddingGemma 300M |
| Unsupervised | Random Feature Selection, Gaussian Random Projection, PCA, UMAP |
| Supervised | ANOVA, PLS, Supervised UMAP |
| Evaluation | Logistic regression, stratified 5-fold with inner validation, Macro-F1 |
| Total | 10 × 3 × 22 conditions × 5 folds = 3,300 evaluations, CPU only |

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
uv run hf auth login      # EmbeddingGemma only: accept the license on the model page first
scripts/pilot.sh          # tests + pilot (1 dataset, 1 encoder, every method, 1 fold)
scripts/run_full.sh       # full benchmark; can be interrupted and resumed
```

## Documentation

| Document | Contents |
|---|---|
| [Methodology](docs/methodology.md) | splits, encoders, reducers, classifier, time and storage measurement |
| [Datasets](docs/datasets.md) | sources, preprocessing and statistics |
| [Execution](docs/execution.md) | CLI, resuming, estimated cost and tests |
| [Results](docs/results.md) | output files, metrics and the tables behind each research question |
| [Kaggle](kaggle/README.md) | remote execution on free CPUs |
| [Limitations](docs/limitations.md) | problems found and cautions for interpretation |

## Layout

```
configs/   the single benchmark configuration
src/       the frozen_embedding_compression package
scripts/   pilot, full run, cost estimate and diagnostics
tests/     automated tests
docs/      documentation
kaggle/    remote execution on Kaggle
data/      datasets (not versioned)
cache/     embeddings (not versioned)
results/   tables, splits, statistics and logs
```
