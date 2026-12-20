# Results

Analysis, one folder per research question. Each has its figures (PDF), tables (CSV) and a short reading of them in its README.

| Folder | Question |
|---|---|
| [rq1_compression](rq1_compression/README.md) | How much does each compression level cost, against the original embedding? |
| [rq2_supervision](rq2_supervision/README.md) | Do supervised methods preserve more than unsupervised ones? |
| [rq3_datasets_encoders](rq3_datasets_encoders/README.md) | How do the results vary between datasets and encoders? |
| [rq4_cost](rq4_cost/README.md) | What does each method cost in time and storage? |
| [sensitivity_c_grid](sensitivity_c_grid/README.md) | How often does the classifier hit the limit of the C grid? |

Data and records behind the analysis:

| Path | Contents |
|---|---|
| `tables/fold_results.csv` | one row per condition and fold; everything above derives from it |
| `tables/summary.csv` | mean and standard deviation over folds |
| `tables/c_search.csv` | validation Macro-F1 of each C |
| `tables/predictions.parquet` | individual predictions (not versioned) |
| `raw/`, `logs/` | one directory per condition; execution logs (not versioned) |
| `datasets/`, `splits/` | dataset statistics; role of each example in each fold |
| `models/` | encoder dimensionality, parameters, revision and extraction time |
| `environment/kaggle_runs.csv` | notebook, commit, CPU, duration and memory of every Kaggle run |
| `pilot/`, `calibration/` | local pilot and cost estimate; **not part of the results** |

To rebuild the analysis from the raw results:

```bash
uv run fec aggregate                                          # tables/ and the CSVs of RQ1 to RQ4
uv run python scripts/compare_to_original.py                  # rq1_compression/vs_original.{csv,tex}
uv run --group figures python scripts/make_figures.py         # every PDF and the numbers it draws
```

Without `raw/`, which is not versioned, start from the second command: the scripts only read `tables/fold_results.csv`.

In every figure each method has its own color and marker, except UMAP and Supervised UMAP, which share a color. Supervised
methods use solid lines and filled markers, unsupervised ones dashed lines and hollow markers. Metrics are defined in
[docs/results.md](../docs/results.md).
