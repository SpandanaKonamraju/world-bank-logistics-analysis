from pathlib import Path
import pandas as pd,json
root=Path(__file__).resolve().parents[1];out=root/'outputs'
r=json.loads((out/'results.json').read_text());centres=pd.read_csv(out/'cluster_centres.csv');pred=pd.read_csv(out/'unseen_regression_predictions.csv');metrics=pd.read_csv(out/'regression_metrics.csv');test=metrics[metrics['sample'].eq('holdout')].iloc[0]
rows=[]
for name in ['Bangladesh','China','Costa Rica','El Salvador','France']:
 p=pred[pred.country.eq(name)].iloc[0]
 rows.append(f"{name:<12} {p.infrastructure:>4.1f} {p.predicted_services:>6.3f}  {p.mean_CI95_lower:.3f}-{p.mean_CI95_upper:.3f}  {p.individual_PI95_lower:.3f}-{p.individual_PI95_upper:.3f}")
draft=f'''TRADE INFRASTRUCTURE AND LOGISTICS SERVICE QUALITY
Clustering and Fitting - World Bank LPI 2023 edition (survey year 2022)
SPANDANA KONAMRAJU    Student number: 25104400

[PROPOSED PAGE 1]

Introduction. Reliable movement of goods makes logistics performance worth examining. This investigation uses World Bank infrastructure and logistics-service scores to compare regional patterns, identify country profiles with k-means, and estimate service quality from infrastructure quality using a straight line. One observation represents one economy in the 2023 LPI edition, surveyed in 2022. Both variables are survey-assessment scores from 1 (low) to 5 (high), not measured delivery speeds (World Bank, n.d.).

Data preparation. Analysis uses 138 economies with complete infrastructure and service scores for 2022, corresponding to the 2023 LPI edition. Aggregate entries and economies with missing scores were excluded; valid extremes were retained. Fifteen countries were held out before model fitting, and clustering features were standardised using development data only.

1  Regional comparison of service quality

[Insert Figure 1: 01_regional_bar.png]
Figure 1. Mean service scores by supplied region; n identifies the number of economies. All 138 retained economies have equal weight. Regional classifications are supplied metadata, not verified historical 2022 groupings.

North America has the highest sample mean (4.05), compared with 2.57 in Sub-Saharan Africa. However, their sample sizes are two and 26. Europe and Central Asia contributes 46 economies (33.3% of the sample) with a mean of 3.38. These comparisons describe the available economies, not population-weighted regional performance.

2  Variation within regions

[Insert Figure 2: 02_regional_box.png]
Figure 2. Boxes show quartiles; the internal line is the median and the triangle the mean. Whiskers extend to observations within 1.5 interquartile ranges; other points remain included.

The median service score is 3.50 in Europe and Central Asia and 2.45 in Sub-Saharan Africa. Regional distributions overlap, so a region does not determine an individual country's score. Across all 138 economies, service scores range from 1.8 to 4.4, with median 2.9 and standard deviation 0.644. Small regional samples limit interpretation of their box plots.

[PROPOSED PAGE 2]

3  Selecting country performance groups

K-means uses infrastructure and service quality because they describe complementary logistics capabilities. Fifteen countries are held out before model fitting. Both features are standardised using only the remaining 123 countries. Models use k-means++ initialisation, 50 starts and seed 42. Centres are returned to original score units (scikit-learn developers, n.d.).

[Insert Figure 3: 03_cluster_selection.png]
Figure 3. Mean training silhouette scores for k=2-6; the dashed line identifies the selected k.

Two groups give the highest silhouette score ({r['silhouette']:.3f}), compared with 0.541 for three groups. The selection rule also requires at least ten training countries per group; k=6 fails that condition. These are practical modelling choices, not evidence that countries belong to two natural classes.

4  Centres and held-out country assignments

[Insert Figure 4: 04_clusters_unseen.png]
Figure 4. Circles identify training countries, stars identify labelled centres and diamonds identify 15 held-out countries. Colour indicates group membership; five examples are labelled.

Group 1 contains 73 training economies and centres on infrastructure {centres.iloc[0].infrastructure:.2f} and services {centres.iloc[0].services:.2f}; Group 2 contains 50 and centres on {centres.iloc[1].infrastructure:.2f} and {centres.iloc[1].services:.2f}. They describe lower and higher profiles, respectively. Assignments were identical across ten tested seeds (minimum adjusted Rand index 1.000), although shared survey perceptions and correlated features limit interpretation.

Using the fitted scaler and centres, Bangladesh (2.3, 2.7), Costa Rica (2.7, 2.9) and El Salvador (2.2, 2.7) enter Group 1. China (4.0, 3.8) and France (3.8, 3.8) enter Group 2. All were excluded from fitting. Kuwait enters Group 2 despite a service score of 2.9, showing that an assignment uses both coordinates. The groups segment a performance gradient rather than establish official country categories.

[PROPOSED PAGE 3]

5  Fitting service quality from infrastructure

Ordinary least squares uses infrastructure as x and service quality as y, both in score points. Of the 123 development countries, 83 fit the line and 40 calibrate individual prediction intervals. The 15 held-out countries evaluate it. The fitted relationship is:

Predicted service quality = {r['intercept']:.3f} + {r['slope']:.3f} x infrastructure quality.

A one-point infrastructure difference corresponds to an estimated 0.840-point difference in average service quality. The intercept concerns x=0, outside the score scale, and has no practical country interpretation. This association does not establish causation.

[Insert Figure 5: 05_regression_uncertainty.png]
Figure 5. The line is the OLS fit; shading is an approximate 95% HC3 confidence interval for the mean response. Dashed bounds and vertical prediction bars are 95% marginal split-conformal intervals for individual countries, not measurement error bars.

Held-out R-squared is {test.R_squared:.3f}, RMSE {test.RMSE:.3f} and MAE {test.MAE:.3f} score points. Unequal residual variance (Breusch-Pagan p=0.0059) motivates HC3 covariance for mean uncertainty (statsmodels developers, n.d.). Four influential training observations remain in the main fit. The slope is 0.871 when they are excluded in a sensitivity check, compared with 0.840 in the main model.

For individual uncertainty, the 39th ordered absolute residual among 40 calibration countries gives a half-width of {r['PI_half_width']:.3f} points (Angelopoulos and Bates, 2021). This method assumes exchangeability and targets marginal coverage, not coverage at each input or within every region. Fourteen of 15 held-out scores fall inside; that small check does not prove 95% coverage. Kuwait falls outside. All held-out inputs lie within the fitting range (1.8-4.6).

Country          x  Pred.y    95% mean CI    95% individual PI
{chr(10).join(rows)}
All table quantities are score points. These are held-out country predictions, not future-year forecasts.

Conclusion
The sample shows regional differences alongside within-region variation. Two stable k-means segments distinguish lower and higher logistics profiles. The straight line supports approximate held-out predictions, but survey perceptions, selective country coverage and uncertainty assumptions prevent causal or universal claims. Earlier full-sample exploration also limits the holdout's independence as external validation.

References
World Bank (n.d.) LPI indicator metadata: infrastructure (LP.LPI.INFR.XQ) and services (LP.LPI.LOGS.XQ). Available at: https://databank.worldbank.org/metadataglossary/world-development-indicators/series/LP.LPI.INFR.XQ and https://databank.worldbank.org/metadataglossary/world-development-indicators/series/LP.LPI.LOGS.XQ
scikit-learn developers (n.d.) Clustering. Available at: https://scikit-learn.org/stable/modules/clustering.html
statsmodels developers (n.d.) OLSResults.get_robustcov_results. Available at: https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLSResults.get_robustcov_results.html
Angelopoulos, A.N. and Bates, S. (2021) A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification. Available at: https://arxiv.org/abs/2107.07511
Accessed: 3 December 2026 (all sources).
'''
(root/'report/Logistics_Draft_for_Approval.txt').write_text(draft)
print('Saved proposed editable text:',len(draft.split()),'words including captions, reference URLs and layout markers')
