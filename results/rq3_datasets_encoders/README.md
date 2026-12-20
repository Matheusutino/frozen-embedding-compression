# RQ3: variation between datasets and encoders

Mean Macro-F1 change at 25% of the dimensions, by encoder, in percentage points:

| Encoder | PCA | PLS | ANOVA | Gaussian RP | Random FS | Sup. UMAP | UMAP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Granite (384 dimensions) | −1.41 | −0.01 | −4.28 | −6.48 | −7.68 | −4.61 | −12.27 |
| GTE (768) | −0.64 | −1.05 | −2.92 | −3.27 | −4.09 | −6.56 | −13.41 |
| Nomic (768) | −0.20 | −0.67 | −2.02 | −2.43 | −3.06 | −5.01 | −12.60 |

- For PCA, ANOVA and the two random methods, Granite loses the most and Nomic the least. Granite starts from half the dimensions,
  so 25% leaves 96 instead of 192. PLS and the UMAP variants do not follow this order.
- TREC is the most sensitive dataset for PCA, ANOVA, both random methods and UMAP: −3.1 pp for PCA and −12.1 pp for Random FS
  at 25%. PLS gains 1.2 pp there.
- At 25%, averaged over encoders, PLS has the best mean on 8 of the 10 datasets. PCA is best on the other two, ACL-ARC and Climate
  Detection, where PLS loses 3.9 and 3.7 pp.

These are descriptive observations; no test compares encoders or datasets.

| File | Contents |
|---|---|
| `heatmap_datasets_25.pdf` | change at 25% for each dataset and method, datasets ordered by number of classes |
| `degradation_by_dataset.pdf` | change against the dimensions kept, one panel per dataset |
| `by_dataset.csv`, `by_encoder.csv` | metrics by dataset or encoder, method and level |
