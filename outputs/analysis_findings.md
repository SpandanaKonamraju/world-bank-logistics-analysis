### Executed findings
The complete sample has **138 economies**. K-means selected **k=2**, silhouette **0.630**, with training group sizes **[73, 50]**. These are descriptive performance segments, not verified country classes.

The fitted line is **services = 0.569 + 0.840 × infrastructure**. Holdout RMSE is **0.276 score points**. Calibration-based 95% marginal prediction intervals have half-width **0.537 points**; **14/15** holdout scores lie inside. This small holdout does not establish 95% coverage.

Limitations: survey-based scores, rounded/bounded values, shared perceptions, cross-country confounding, current category labels, missing economies, small holdout, exchangeability and linear-mean assumptions. No causal or future-year claim is made. No valid extremes were deleted from the main analysis.