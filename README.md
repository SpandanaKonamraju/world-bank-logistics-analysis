# World Bank logistics performance analysis

A reproducible country-level investigation of **logistics infrastructure and service quality**, using the **2023 Logistics Performance Index edition (survey/API year 2022)**. One row represents one economy. Both indicators are scores from **1 (low) to 5 (high)**.

## Open the dataset

**[View the cleaned data table](world-bank-logistics-data.csv)** · **[Understand the columns](DATA_DICTIONARY.md)**

The CSV contains **138 economies × 8 columns**, with readable column names and one economy per row. It is an exact copy of the cleaned analysis table; raw downloads remain under `data/raw/`. For the source definitions and units, see the column guide and references.

## Start here

1. Open [the executed notebook](Logistics_Performance.ipynb) to follow the code and saved outputs.
2. Read [the findings](outputs/analysis_findings.md) for calculated results and limitations.
3. Read [the cleaning guide](DATA_PREPARATION.md) to understand how raw records become the analysis sample.
4. Browse [the five figures and result tables](outputs/).
5. See [verification](VERIFICATION.md) for executed checks and remaining limits.
6. See [references](REFERENCES.md) for data definitions and methods.

## What is included?

| Location | Contents |
|---|---|
| `data/raw/` | Unmodified official ZIP downloads, extracted CSVs, country/indicator metadata and a source/hash manifest |
| `data/processed/` | Cleaned sample and saved development, holdout, regression-training and calibration splits |
| `Logistics_Performance.ipynb` | Executed, explained analysis: inspection, cleaning, summaries, clustering, fitting and predictions |
| `outputs/` | Five figures in PNG/SVG, audit tables, descriptive statistics, centres, diagnostics and complete prediction tables |
| `scripts/build_notebook.py` | Source used to generate the notebook; rebuilding replaces its saved outputs until rerun |
| `scripts/verify_notebook.py` | Notebook structure, source-hash and saved-result verification |
| `requirements.txt` | Exact versions recorded for the analysis environment |
| `report/` | **Unapproved text draft**, local editorial review and draft-generation script; no final PDF |
| `PROJECT_CONTEXT.md` | Original project context and authorship disclosures |

## Analysis in plain language

- **Preparation:** join two indicators by country identifier, select 2022, exclude aggregates and missing scores, retain valid extremes. Final sample: **138 economies**.
- **Clustering:** standardise infrastructure and services using 123 development economies only; compare cluster counts and fit k-means. Fifteen excluded economies receive unseen membership predictions.
- **Fitting:** estimate service score from infrastructure score using a straight line. Of the development sample, 83 economies fit the line and 40 calibrate prediction intervals; the 15 held-out economies evaluate it.
- **Uncertainty:** HC3 gives approximate mean-response confidence intervals; split-conformal calibration gives marginal individual prediction intervals under exchangeability. Neither is measurement uncertainty.
- **Interpretation:** cross-country association does not establish causation. Clusters describe performance segments, not official classes. No separate classification model is used.

## The five figures

| Figure | Purpose |
|---|---|
| [Regional bar chart](outputs/01_regional_bar.png) | Compare mean service scores across regions, with sample counts |
| [Regional box plot](outputs/02_regional_box.png) | Show medians, spread and unusual observations |
| [Silhouette plot](outputs/03_cluster_selection.png) | Support the choice of cluster count |
| [Cluster results](outputs/04_clusters_unseen.png) | Show groups, centres in original units and unseen assignments |
| [Regression and uncertainty](outputs/05_regression_uncertainty.png) | Show the fitted line, mean confidence band and individual prediction intervals |

## Reproduce the analysis

The recorded environment is Python 3.14.7; package versions are in `requirements.txt` and `outputs/environment.json`. Run these commands from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter nbconvert --execute --to notebook --inplace --ExecutePreprocessor.timeout=180 Logistics_Performance.ipynb
python scripts/verify_notebook.py
```

Alternatively open the notebook in Jupyter and choose **Restart Kernel and Run All Cells**, with this repository as the working directory. The preserved raw files make a fresh download unnecessary. Fresh installation on another computer has **not** been verified. The notebook contains no required external API credentials.

## Project status and limitations

Project owner: **Spandana Konamraju**. The analysis has been executed and checked; the three-page report is still a draft and has not been submitted. Development provenance and authorship are documented in [project context](PROJECT_CONTEXT.md).

The original LPI edition covers 139 economies; this WDI extraction supplies 138 complete pairs and does not manually add Taiwan, China. Region metadata are not verified historical 2022 classifications. Early full-sample exploration limits the holdout's independence as external validation. Full assumptions and limitations are in the notebook and verification record.

This repository is the analysis package, **not an official World Bank publication**. Cite the World Bank as the data source. Raw files retain their original provenance and applicable source terms; no new licence or ownership claim is applied to third-party data. Private runtime/authentication files and local backups are excluded.
