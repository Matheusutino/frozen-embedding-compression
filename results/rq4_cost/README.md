# RQ4: cost in time and storage

Mean over the 30 dataset × encoder pairs and 5 folds, on one CPU type (Intel Xeon 2.20 GHz, 1 thread):

| Method | Fit, 75% (s) | Fit, 50% (s) | Fit, 25% (s) | Transform + predict at 25% (ms per 1,000 texts) |
|---|---:|---:|---:|---:|
| Original | – | – | – | 2.5 |
| Random Feature Selection | 0.01 | 0.01 | < 0.01 | 1.6 |
| ANOVA | 0.03 | 0.02 | 0.02 | 2.4 |
| Gaussian Random Projection | 0.06 | 0.04 | 0.02 | 5.6 |
| PCA | 0.42 | 0.42 | 0.42 | 5.8 |
| PLS | 114.9 | 70.6 | 31.7 | 13.3 |
| Supervised UMAP | 92.2 | 59.9 | 34.3 | 6,244 |
| UMAP | 86.5 | 55.1 | 31.6 | 6,256 |

- PCA and PLS reach similar quality at 25%, but PLS takes about 75 times longer to fit.
- For PCA, PLS and the Gaussian projection, transforming new texts costs more than the smaller classifier saves. Only feature
  selection can be faster than the original here. The differences are milliseconds per 1,000 texts, except for UMAP.
- Both UMAP variants take about 6 s per 1,000 texts, because new points are placed by searching the training data.
- The embedding matrix shrinks in proportion to the dimensions kept, for every method.

Reduction happens after the encoder and does not make it faster.

| File | Contents |
|---|---|
| `tradeoff_fit_time.pdf` | quality against fitting time, with the Pareto frontier of the reducers |
| `time_by_level.pdf` | fitting time, time of the whole condition, and time relative to 75% |
| `tradeoff.csv` | quality, times and sizes; its Pareto flags also include Original |
