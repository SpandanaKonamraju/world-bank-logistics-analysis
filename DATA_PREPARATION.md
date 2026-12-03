# Data preparation and audit

## Indicators and observations

- `LP.LPI.INFR.XQ`: Logistics performance index: Quality of trade and transport-related infrastructure (1=low to 5=high).
- `LP.LPI.LOGS.XQ`: Logistics performance index: Competence and quality of logistics services (1=low to 5=high).

Use 2022 columns only, corresponding to the 2023 edition. Country identifiers and year are join keys; identifiers and region labels are never clustering features. See `REFERENCES.md` for definitions and download links.

## Executed record counts (each indicator) shows

| Step | Records |
|---|---:|
| Raw entries | 266 |
| Aggregate entries excluded using metadata | 48 |
| Unclassified INX entry excluded (missing scores, unmatched metadata) | 1 |
| Economy records remaining | 217 |
| Economies missing the selected-year score | 79 |
| Available values and complete joined pairs | 138 |
| Duplicate country-year records | 0 |
| Invalid score values | 0 |

No missing value was replaced with zero. No imputation or automatic outlier removal was performed. Both variables must be finite and within the official 1–5 scale. Valid extremes and influential observations remain. Audit and exclusion tables under `outputs/` record which entries were excluded and why. The notebook checks joins and rejects unexpected unmatched identifiers.

## Model preparation

A fixed seed of 42 preserves reproducible splits. Fifteen countries are excluded before fitting models or the scaler. The other 123 fit the clustering scaler and k-means. Regression further splits these 123 into 83 proper-training and 40 calibration observations. Individual split CSVs are retained in `data/processed/`.

Standardisation prevents differences in feature spread from determining distances. The scaler is fitted on development data only and reused for held-out countries. Cluster centres are converted back to score units. Regression uses the original score units without a logarithmic transformation.

## Important limitations

The sample covers available scores, not a random sample of every economy. Regional means give each economy equal weight. Supplied metadata classifications are not verified period-specific labels. Both scores are perception-based and may share respondent effects. Missingness, dependence between economies, and small regional samples affect interpretation. Earlier dataset exploration means the holdout is not wholly independent external evidence.

The raw archives and extracted files are immutable inputs. `data/raw/manifest.json` records original URLs, retrieval date and SHA-256 hashes. Detailed execution evidence is in `VERIFICATION.md`.
