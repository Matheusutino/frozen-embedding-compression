# Execution

## Commands

All of them run through `uv run`.

| Command | What it does |
|---|---|
| `fec prepare` | downloads, verifies, preprocesses and splits the datasets |
| `fec tokens` | token and truncation statistics, using the tokenizer only |
| `fec embed` | extracts the missing embeddings |
| `fec run` | runs the missing conditions and updates the tables |
| `fec aggregate` | rebuilds the tables from the fold results |
| `fec status` | progress per dataset and encoder |

Subsets use the names in `configs/benchmark.yaml`:

```bash
uv run fec run --datasets trec isear --encoders gte_modernbert --methods original pca pls --ratios 0.5 0.25 --folds 0 1
```

| Option | Effect |
|---|---|
| `fec run --all` | required to run without any filter |
| `--max-hours H` on `run` and `embed` | stops cleanly before starting new work after H hours |
| `fec embed --threads N` | extraction threads |
| `fec --storage DIR <command>` | uses DIR for `data/`, `cache/` and `results/` |
| `fec --results DIR <command>` | changes only the results directory |

## Resuming

Each condition writes `record.json` last and atomically. It is reused only if its fingerprint (data, splits, embeddings,
hyperparameters, threads) is the same; if anything changed, it is recomputed. Failed conditions stay pending and are retried on
the next run. Aggregation refuses to mix different configurations.

Embeddings are part of the fingerprint: when changing machines, move `cache/` together with `results/`.

## Estimated cost

Measured on an Intel i5-13420H with 88 calibration conditions (smallest and largest dataset, 384 and 768 dimensions, 1 fold) and
interpolated for the rest.

| Stage | Hours |
|---|---:|
| Embedding extraction | 1.9 |
| PLS | 8.0 |
| Supervised UMAP | 7.6 |
| UMAP | 7.5 |
| Other methods | 0.4 |
| **Total** | **about 25** |

Banking77 accounts for 8.4 h. The extraction share of Nomic was extrapolated from GTE.
To redo the estimate: `scripts/calibrate.sh`. Avoid other workloads during a run and do not run two copies: time is one of the results.

On Kaggle's free CPUs, expect about twice that time; see [kaggle/README.md](../kaggle/README.md). The final run took 61 notebook
hours there, spread over 17 notebooks with at most five at a time.

## Tests

`uv run pytest` does not use the network. `tests/test_real_data.py` audits the datasets already prepared with an independent
reimplementation of the preprocessing rules, and is skipped when they do not exist.
