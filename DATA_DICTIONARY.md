# Dataset column guide

Open [world-bank-logistics-data.csv](world-bank-logistics-data.csv) for the complete cleaned dataset: **138 rows and 8 columns**. One row is one economy in the 2023 LPI edition, using 2022 survey/API values. This root-level file is an exact convenience copy of `data/processed/logistics_2022_clean.csv`, not a separate dataset or a new download.

| Column | Meaning | Units / interpretation |
|---|---|---|
| `country` | Economy name supplied by World Bank | Text; includes economies, not only sovereign states |
| `iso3` | Stable three-character World Bank economy identifier | Identifier; never used as a numerical model feature |
| `infrastructure` | Quality of trade and transport-related infrastructure, `LP.LPI.INFR.XQ` | Survey score: 1 low to 5 high |
| `region` | Region supplied in the downloaded country metadata | Category; not verified historical 2022 classification |
| `income_group` | Income group supplied in the downloaded country metadata | Category; not verified historical 2022 classification |
| `services` | Competence and quality of logistics services, `LP.LPI.LOGS.XQ` | Survey score: 1 low to 5 high |
| `api_year` | Selected WDI observation year | 2022 |
| `lpi_edition` | Publication edition of the LPI | 2023 |

## Reading and using the table data

Higher scores indicate stronger perceived performance. Scores are not percentages, delivery times or physical measurements. The two score columns are used for k-means; infrastructure is x and services is y for regression. Category labels and identifiers are excluded from distance calculations.

The table contains only complete pairs: no score is missing or imputed. Aggregate entries, the unmatched unclassified record and economies missing scores were excluded. Valid extremes remain. See [preparation](DATA_PREPARATION.md), [original sources](REFERENCES.md), and the [raw-file manifest](data/raw/manifest.json).

Use the split CSVs in `data/processed/` when reproducing model evaluation. Fitting a model on all 138 rows would invalidate the saved holdout evaluation.

## Refreshing this convenience export

After rerunning the notebook, refresh and verify the root-level copy:

```bash
python scripts/export_dataset.py
```

No model is refitted by this export. Cite the World Bank as the original data source; this repository provides the cleaned analysis copy.
