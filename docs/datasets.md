# Datasets

All datasets are used in full. Official splits are merged before deduplication, and revisions are pinned in
`configs/benchmark.yaml`. The number of examples and classes is checked on every preparation.

| CLI name | Source | Original | Duplicates | Conflicting | Final | Classes | Imbalance |
|---|---|---:|---:|---:|---:|---:|---:|
| `climate_detection` | climatebert/climate_detection | 1,700 | 0 | 0 | 1,700 | 2 | 3.5 |
| `acl_arc` | kejian/ACL-ARC | 1,941 | 477 | 67 | 1,397 | 6 | 12.3 |
| `bbc_news` | SetFit/bbc-news | 2,225 | 101 | 0 | 2,124 | 5 | 1.4 |
| `tweet_eval_irony` | cardiffnlp/tweet_eval, irony | 4,601 | 0 | 0 | 4,601 | 2 | 1.1 |
| `amazon_counterfactual` | amazon-science (GitHub), EN | 5,023 | 0 | 0 | 5,023 | 2 | 4.3 |
| `financial_phrasebank` | takala/financial_phrasebank, 50agree | 4,846 | 6 | 4 | 4,836 | 3 | 4.8 |
| `sms_spam` | ucirvine/sms_spam | 5,574 | 414 | 0 | 5,160 | 2 | 7.0 |
| `trec` | SetFit/TREC-QC, coarse | 5,952 | 81 | 0 | 5,871 | 6 | 14.4 |
| `isear` | savalera/isear-from-original | 7,666 | 55 | 130 | 7,481 | 7 | 1.0 |
| `banking77` | PolyAI/banking77 | 13,083 | 12 | 0 | 13,071 | 77 | 3.0 |

No dataset contained null or empty texts, or missing or invalid labels. Imbalance is the ratio between the largest and the smallest class.

## Preprocessing

Each removed example is counted under the first rule that applies, which guarantees `n_original = n_final + n_removed`:

1. null text;
2. empty or whitespace-only text;
3. missing label;
4. invalid label;
5. text with conflicting labels: every occurrence is removed;
6. duplicate text with the same label: the first occurrence is kept.

Duplicates are identified through Unicode NFKC normalization and whitespace collapsing. Case differences are **not** ignored.
Normalization is used for comparison only; the encoder receives the original text. There is no sampling, balancing,
imputation, linguistic cleaning or label correction.

## Groups

| Dataset | Group | Reason |
|---|---|---|
| ACL-ARC | citing paper | one paper contributes up to 62 examples |
| ISEAR | respondent | each person wrote up to seven reports |

The other datasets carry no source identifier.

## Choice of sources

- **Amazon Counterfactual:** the `mteb/amazon_counterfactual` mirror holds 335 of the 670 test examples. The official release is used instead.
- **ISEAR:** the `original` version is used rather than `filtered`, which already drops examples.
- **BBC News:** the distributed version is lowercased and is used as is.

## Files

In `results/datasets/`: `preprocessing_stats.csv`, `class_distribution.csv` (before and after), `conflicting_duplicates.csv`,
`sources.csv` (with SHA-256), `token_stats.csv` and `split_summary.csv`. Removed examples, with text and reason, are kept in
`data/processed/*_removed.parquet`.
