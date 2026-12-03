# Data and method references

All links below were used in the project. Repository documentation is not a replacement for attribution in the report. Access date: 3 December 2026.

## Official data and definitions

- World Bank (n.d.). [Infrastructure indicator](https://data.worldbank.org/indicator/LP.LPI.INFR.XQ) and [official definition](https://databank.worldbank.org/metadataglossary/world-development-indicators/series/LP.LPI.INFR.XQ).
- World Bank (n.d.). [Logistics-services indicator](https://data.worldbank.org/indicator/LP.LPI.LOGS.XQ) and [official definition](https://databank.worldbank.org/metadataglossary/world-development-indicators/series/LP.LPI.LOGS.XQ).
- Official CSV ZIP downloads: [infrastructure](https://api.worldbank.org/v2/en/indicator/LP.LPI.INFR.XQ?downloadformat=csv) and [services](https://api.worldbank.org/v2/en/indicator/LP.LPI.LOGS.XQ?downloadformat=csv). Preserved copies, metadata, retrieval dates and hashes are in `data/raw/`.
- World Bank. [API basic call structures](https://datahelpdesk.worldbank.org/knowledgebase/articles/898581-api-basic-call-structures). This project downloaded complete ZIP tables; paginated API JSON retrieval was not used.

## Methods used

- scikit-learn developers (n.d.). [Clustering](https://scikit-learn.org/stable/modules/clustering.html): k-means and silhouette methodology.
- statsmodels developers (n.d.). [OLSResults.get_robustcov_results](https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLSResults.get_robustcov_results.html): robust coefficient covariance, including HC3. This does not itself supply valid individual prediction intervals.
- Angelopoulos, A.N. and Bates, S. (2021). [A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification](https://arxiv.org/abs/2107.07511): calibration and marginal prediction coverage assumptions.

Computed results are produced by the included notebook; external sources are not cited as evidence of this project's calculated metrics.
