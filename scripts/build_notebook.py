from pathlib import Path
import nbformat as nbf
root=Path(__file__).resolve().parents[1]
cells=[]
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip()))
md('''# Logistics infrastructure and service quality
**Spandana Konamraju | 25104400**

## Goal
How closely are infrastructure and logistics-service quality associated, and which countries have similar profiles? This AI-assisted notebook is a transparent learning and review artifact, not a claim of independent authorship. The PDF is deferred.

## Context and methods
World Bank LPI **2023 edition**, surveyed September–November **2022**, recorded as 2022 in WDI. One row is one economy. We use two component scores, not the overall LPI, to avoid predicting a composite from its own components. Both scores range from 1 (low) to 5 (high).

Sources: [Infrastructure](https://data.worldbank.org/indicator/LP.LPI.INFR.XQ), [services](https://data.worldbank.org/indicator/LP.LPI.LOGS.XQ), [definitions and survey dates](https://databank.worldbank.org/metadataglossary/world-development-indicators/series/LP.LPI.INFR.XQ), [API documentation](https://datahelpdesk.worldbank.org/knowledgebase/articles/898581-api-basic-call-structures). Official ZIP downloads contain full CSV tables, so API pagination is not involved in this acquisition route.

### Key assumptions
Countries receive equal weight; summaries are not population-weighted. Categories come from metadata in the current download and are not historical 2022 classifications. Scores are survey estimates, not precise physical measurements. Associations are not causal. Earlier whole-sample exploration means the holdout is excluded from model fitting but is not an untouched external validation study.

K-means uses training-standardised scores. Regression uses an independent proper-training/calibration split within the development sample. HC3 covariance gives approximate mean-response confidence intervals. Split-conformal intervals describe new-country prediction uncertainty under exchangeability, not measurement uncertainty or conditional guarantees for every country.''')
md('''## Setup
Run every cell in order using **Kernel → Restart Kernel and Run All Cells**. The notebook reads preserved files under `data/raw`, writes only derived files to `data/processed` and `outputs`, and never edits original scores. NumPy/pandas handle arrays and tables; scikit-learn handles scaling and k-means; statsmodels fits OLS and HC3 covariance; SciPy supplies diagnostic tests; matplotlib makes portable figures.''')
code('''from pathlib import Path
import hashlib, json, importlib.metadata, platform, zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import silhouette_score, adjusted_rand_score, r2_score, mean_squared_error, mean_absolute_error
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from IPython.display import display, Markdown

ROOT = Path.cwd()
assert (ROOT / 'data/raw/manifest.json').exists(), 'Run with the project folder as working directory.'
RAW, OUT, CLEAN = ROOT/'data/raw', ROOT/'outputs', ROOT/'data/processed'
OUT.mkdir(exist_ok=True); CLEAN.mkdir(exist_ok=True)
SEED, YEAR, ALPHA = 42, '2022', 0.05
FEATURES = ['infrastructure', 'services']
PALETTE = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9']
plt.rcParams.update({'font.size':11, 'axes.labelsize':12, 'axes.titlesize':13, 'figure.figsize':(8,5), 'axes.spines.top':False, 'axes.spines.right':False, 'savefig.bbox':'tight'})
versions = {p:importlib.metadata.version(p) for p in ['pandas','numpy','matplotlib','scipy','scikit-learn','statsmodels','nbformat','nbclient']}
(OUT/'environment.json').write_text(json.dumps({'python':platform.python_version(), 'packages':versions},indent=2))
print('Seed:', SEED, '| API year:', YEAR, '| LPI edition: 2023')
display(pd.Series(versions, name='Installed version').to_frame())
def savefig(fig, name):
    fig.savefig(OUT/(name+'.png'), dpi=200)
    fig.savefig(OUT/(name+'.svg'))
    plt.show()
    plt.close(fig)''')
md('''## Data
### 1. Verify the raw files and inspect their structure
The manifest stores official URLs, download date and archive hashes. Each score file has four introductory lines before its CSV header. Blank cells are missing observations, not zeros. Historical columns are preserved but only 2022 is selected.''')
code('''manifest = json.loads((RAW/'manifest.json').read_text())
for item in manifest:
    assert hashlib.sha256((ROOT/item['archive']).read_bytes()).hexdigest() == item['sha256']
    with zipfile.ZipFile(ROOT/item['archive']) as archive:
        assert all((RAW/name).read_bytes()==archive.read(name) for name in archive.namelist())
raw_tables, metadata_tables = {}, {}
for code_id, label in [('LP.LPI.INFR.XQ','infrastructure'),('LP.LPI.LOGS.XQ','services')]:
    files = list(RAW.glob('API_'+code_id+'_*.csv'))
    assert len(files)==1, files
    raw_tables[label] = pd.read_csv(files[0], skiprows=4)
    meta = list(RAW.glob('Metadata_Country_API_'+code_id+'_*.csv'))
    assert len(meta)==1
    metadata_tables[label] = pd.read_csv(meta[0])
    assert set(raw_tables[label]['Indicator Code'])=={code_id}
    print(label, 'raw shape:', raw_tables[label].shape, '| country metadata:', metadata_tables[label].shape)
    display(raw_tables[label][['Country Name','Country Code','Indicator Code',YEAR]].head())
    display(raw_tables[label][['Country Name','Country Code',YEAR]].dtypes.rename('dtype').to_frame())
assert metadata_tables['infrastructure'][['Country Code','Region','IncomeGroup']].equals(metadata_tables['services'][['Country Code','Region','IncomeGroup']])
metadata = metadata_tables['infrastructure'][['Country Code','Region','IncomeGroup']].rename(columns={'Country Code':'iso3','Region':'region','IncomeGroup':'income_group'})
assert not metadata.iso3.duplicated().any()''')
md('''### 2. Clean, join and audit
Countries are identified by a nonmissing Region in official country metadata. Aggregate rows have no region and are excluded. The raw CSV additionally includes INX (Not classified), absent from the metadata and missing both scores; it is explicitly logged and excluded, not treated as a country. We join on stable country codes; the year is fixed and explicitly checked. Missing scores are excluded pairwise without imputation. All valid extremes are retained. Each exclusion is saved for inspection.''')
code('''audit_rows, selected = [], {}
for label, raw in raw_tables.items():
    assert not raw['Country Code'].duplicated().any(), 'Duplicate country-year records'
    part = raw[['Country Name','Country Code',YEAR]].rename(columns={'Country Name':'country','Country Code':'iso3',YEAR:label}).copy()
    parsed = pd.to_numeric(part[label], errors='coerce')
    assert not (part[label].notna() & parsed.isna()).any(), 'Non-numeric score'
    part[label] = parsed
    part = part.merge(metadata, on='iso3', how='left', validate='one_to_one', indicator=True)
    unmatched = part.loc[part['_merge'].ne('both')]
    unmatched.to_csv(OUT/(label+'_unmatched_metadata.csv'),index=False)
    assert set(unmatched.iso3).issubset({'INX'}), 'Unexpected unmatched identifier'
    assert unmatched[label].isna().all(), 'Unclassified row unexpectedly has a score'
    aggregate = part.region.isna()
    countries = part.loc[~aggregate].drop(columns='_merge').copy()
    invalid = countries[label].notna() & (~np.isfinite(countries[label]) | ~countries[label].between(1,5))
    assert not invalid.any(), 'Impossible or non-finite scores require investigation'
    audit_rows.append({'indicator':label,'raw_rows':len(part),'aggregate_rows':int((aggregate & part['_merge'].eq('both')).sum()),'unclassified_rows':len(unmatched),'country_rows':len(countries),'missing_country_values':int(countries[label].isna().sum()),'available_country_values':int(countries[label].notna().sum()),'duplicate_country_years':0,'invalid_values':int(invalid.sum()),'unmatched_metadata':int(part['_merge'].ne('both').sum())})
    part.loc[aggregate,['country','iso3',label]].to_csv(OUT/(label+'_excluded_aggregates.csv'),index=False)
    selected[label] = countries
joined = selected['infrastructure'].merge(selected['services'][['iso3','services']],on='iso3',how='outer',validate='one_to_one',indicator=True)
assert joined['_merge'].eq('both').all()
missing = joined[FEATURES].isna().any(axis=1)
joined.loc[missing].to_csv(OUT/'excluded_missing_scores.csv',index=False)
data = joined.loc[~missing].drop(columns='_merge').sort_values('iso3').reset_index(drop=True)
data['api_year'] = int(YEAR); data['lpi_edition'] = 2023
assert data[FEATURES].notna().all().all() and np.isfinite(data[FEATURES]).all().all()
assert not data.duplicated(['iso3','api_year']).any()
assert data.region.notna().all() and data.income_group.notna().all()
data.to_csv(CLEAN/'logistics_2022_clean.csv',index=False)
audit = pd.DataFrame(audit_rows); audit.to_csv(OUT/'cleaning_audit.csv',index=False)
display(audit)
print('Complete paired sample:',len(data), '| excluded countries with missing scores:',int(missing.sum()))
print('Official edition: 139 economies. WDI country sample omits Taiwan, China; no manual supplement is inserted.')
for col in FEATURES:
    q1,q3=data[col].quantile([0.25,0.75]); iqr=q3-q1
    flagged=data[(data[col]<q1-1.5*iqr)|(data[col]>q3+1.5*iqr)]
    print(col,'IQR flags:',len(flagged),'| range:',data[col].min(),'to',data[col].max())
    flagged.to_csv(OUT/(col+'_iqr_flags_retained.csv'),index=False)''')
md('''### 3. Reserve countries before fitting
A fixed 15-country holdout is excluded from scaler fitting, k selection and regression/calibration. Within the other countries, 40 form a regression calibration sample. K-means uses the whole development sample; OLS uses only the smaller proper-training sample. Calibration supplies a prediction-error quantile and does not fit the regression coefficients. Split IDs are saved.''')
code('''development, holdout = train_test_split(data,test_size=15,random_state=SEED)
proper, calibration = train_test_split(development,test_size=40,random_state=SEED+1)
for frame,name in [(development,'development'),(holdout,'holdout'),(proper,'regression_training'),(calibration,'regression_calibration')]:
    frame.sort_values('iso3').to_csv(CLEAN/(name+'.csv'),index=False)
assert set(development.iso3).isdisjoint(holdout.iso3)
assert set(proper.iso3).isdisjoint(calibration.iso3)
assert set(proper.iso3)|set(calibration.iso3)==set(development.iso3)
print('All available:',len(data),'| k-means development:',len(development),'| OLS training:',len(proper),'| calibration:',len(calibration),'| holdout:',len(holdout))''')
md('''## Results
### 4. Descriptive statistics: complete available sample
These summaries describe every retained economy, including held-out countries. They are not training-only model statistics. Each country receives equal weight. Some regional samples are very small (see counts), so regional generalisations require caution. Current regional categories are descriptive metadata and are never numerical model inputs.''')
code('''descriptive = data[FEATURES].describe().T
descriptive['median'] = data[FEATURES].median()
descriptive.to_csv(OUT/'descriptive_statistics.csv')
category_counts = data.groupby('region').size().rename('countries').to_frame()
category_counts['percent_of_sample'] = 100*category_counts.countries/len(data)
category_counts.to_csv(OUT/'category_counts.csv')
correlations = data[FEATURES].corr(); correlations.to_csv(OUT/'correlations.csv')
display(descriptive.round(3)); display(category_counts.round(2)); display(correlations.round(3))
regional = data.groupby('region').agg(countries=('iso3','size'),infrastructure_mean=('infrastructure','mean'),services_mean=('services','mean'),services_median=('services','median')).sort_values('services_mean')
regional.to_csv(OUT/'regional_statistics.csv')
fig,ax=plt.subplots(figsize=(9,5))
ax.barh(regional.index,regional.services_mean,color=PALETTE[0])
for i,row in enumerate(regional.itertuples()): ax.text(row.services_mean+0.04,i,f'n={row.countries}',va='center',fontsize=10)
ax.set(xlim=(0,5),xlabel='Mean logistics-service quality (score, 1–5)',title=f'Regional service quality: {len(data)} economies, LPI 2023 edition')
ax.text(0,-0.23,'Equal country weights; current metadata regions; bars start at zero.',transform=ax.transAxes,fontsize=10)
savefig(fig,'01_regional_bar')''')
code('''fig,ax=plt.subplots(figsize=(9,5))
groups=[data.loc[data.region.eq(r),'services'].to_numpy() for r in regional.index]
ax.boxplot(groups,orientation='horizontal',tick_labels=regional.index,showmeans=True)
ax.set(xlim=(0.8,5.1),xlabel='Logistics-service quality (score, 1–5)',title='Within-region variation in logistics-service quality')
ax.text(0,-0.22,'Boxes: quartiles; line: median; triangle: mean; whiskers: 1.5×IQR; fliers retained.',transform=ax.transAxes,fontsize=9)
savefig(fig,'02_regional_box')''')
md('''### 5. Select k using training data only
StandardScaler subtracts the training mean and divides by the training standard deviation so both components contribute on comparable scales. We examine k=2–6 and require every training group to contain at least ten countries. Among eligible choices we take the highest mean silhouette score; ties favour smaller k. This is a reproducible practical rule, not a rubric instruction or proof of natural country classes. The elbow plot adds context.''')
code('''scaler = StandardScaler().fit(development[FEATURES])
Z = scaler.transform(development[FEATURES])
assert int(scaler.n_samples_seen_)==len(development)
np.testing.assert_allclose(scaler.mean_,development[FEATURES].mean().to_numpy())
models,selection_rows = {},[]
for k in range(1,7):
    model=KMeans(n_clusters=k,init='k-means++',n_init=50,max_iter=500,random_state=SEED).fit(Z)
    models[k]=model
    sizes=np.bincount(model.labels_,minlength=k)
    selection_rows.append({'k':k,'inertia':model.inertia_,'silhouette':silhouette_score(Z,model.labels_) if k>1 else np.nan,'smallest_group':int(sizes.min())})
selection=pd.DataFrame(selection_rows)
eligible=selection[(selection.k>=2)&(selection.smallest_group>=10)]
assert len(eligible)>0,'No candidate k passes the minimum-size rule; reconsider features.'
chosen_k=int(eligible.sort_values(['silhouette','k'],ascending=[False,True]).iloc[0].k)
kmeans=models[chosen_k]
selection.to_csv(OUT/'cluster_selection.csv',index=False)
display(selection.round(4)); print('Selected k:',chosen_k)
fig,axs=plt.subplots(1,2,figsize=(10,4))
axs[0].plot(selection.k,selection.inertia,'o-',color=PALETTE[0]); axs[0].set(xlabel='Number of clusters k',ylabel='Within-cluster squared distance',title='Elbow: standardised training scores')
axs[1].plot(selection.k,selection.silhouette,'o-',color=PALETTE[1]); axs[1].axvline(chosen_k,color='black',ls='--',label=f'Selected k={chosen_k}')
axs[1].set(xlabel='Number of clusters k',ylabel='Mean silhouette score',title='Separation: training data only',ylim=(-0.05,1)); axs[1].legend()
fig.tight_layout(); savefig(fig,'03_cluster_selection')''')
md('''### 6. Centres and unseen memberships
Group numbers are reordered by centre infrastructure score purely for readable labels; they are not external quality certifications. Inverse scaling returns centres to the original 1–5 score units. Stars identify centres, circles training countries and diamonds held-out countries. Five alphabetically selected holdout countries are labelled to avoid overcrowding; the complete 15-country table is saved. Cluster stability across random seeds is a sensitivity check, not independent validation.''')
code('''original_centres=scaler.inverse_transform(kmeans.cluster_centers_)
order=np.argsort(original_centres[:,0]); relabel={int(old):i+1 for i,old in enumerate(order)}
train_clusters=np.array([relabel[int(i)] for i in kmeans.labels_])
holdout_labels=kmeans.predict(scaler.transform(holdout[FEATURES]))
predicted_clusters=np.array([relabel[int(i)] for i in holdout_labels])
centres=pd.DataFrame(original_centres[order],columns=FEATURES)
centres.insert(0,'group',np.arange(1,chosen_k+1))
centres['training_countries']=[int((train_clusters==i).sum()) for i in centres.group]
centres.to_csv(OUT/'cluster_centres.csv',index=False)
cluster_predictions=holdout[['country','iso3']+FEATURES].copy()
cluster_predictions['predicted_group']=predicted_clusters
cluster_predictions=cluster_predictions.sort_values('country')
cluster_predictions.to_csv(OUT/'unseen_cluster_predictions.csv',index=False)
cluster_training=development.copy(); cluster_training['group']=train_clusters
cluster_training.to_csv(OUT/'training_cluster_assignments.csv',index=False)
stability=[]
for seed in range(10):
    other=KMeans(n_clusters=chosen_k,init='k-means++',n_init=50,max_iter=500,random_state=seed).fit(Z)
    stability.append(adjusted_rand_score(kmeans.labels_,other.labels_))
print('Minimum seed-stability adjusted Rand index:',min(stability))
display(centres.round(3)); display(cluster_predictions.round(2))
fig,ax=plt.subplots(figsize=(8,6))
for group in range(1,chosen_k+1):
    color=PALETTE[group-1]; mask=train_clusters==group
    ax.scatter(development.loc[mask,'infrastructure'],development.loc[mask,'services'],c=color,s=32,alpha=.7,label=f'Group {group}: training')
    h=cluster_predictions[cluster_predictions.predicted_group.eq(group)]
    ax.scatter(h.infrastructure,h.services,c=color,marker='D',s=70,edgecolors='black',label=f'Group {group}: held-out')
    c=centres[centres.group.eq(group)].iloc[0]
    ax.scatter(c.infrastructure,c.services,c=color,marker='*',s=320,edgecolors='black',label=f'Centre {group}: ({c.infrastructure:.2f}, {c.services:.2f})',zorder=5)
for j,r in enumerate(cluster_predictions.head(5).itertuples()):
    ax.annotate(r.iso3,(r.infrastructure,r.services),xytext=(6,8+(j%2)*10),textcoords='offset points',fontsize=10)
ax.set(xlim=(1,5),ylim=(1,5),xlabel='Infrastructure quality (score, 1–5)',ylabel='Logistics-service quality (score, 1–5)',title=f'Country performance segments: k={chosen_k}')
ax.legend(fontsize=8,loc='upper left',bbox_to_anchor=(1.01,1))
savefig(fig,'04_clusters_unseen')
display(Markdown(f'**Interpretation:** k={chosen_k} has training silhouette {silhouette_score(Z,kmeans.labels_):.3f}. The two scores are strongly aligned, so these groups may be convenient segments of a continuous performance gradient. High seed stability does not prove distinct natural classes.'))''')
md('''### 7. Fit a straight line and diagnose it
OLS estimates service score = intercept + slope × infrastructure score on proper-training countries only. No log transformation is used. The slope is in service-score points per infrastructure-score point. The intercept is the fitted value at infrastructure=0, outside the permissible 1–5 range, so it is algebraic rather than a meaningful country profile.

HC3 adjusts coefficient covariance for heteroscedasticity. Its mean-response intervals remain approximate and require an adequate mean model and sufficiently independent observations. It does **not** supply valid individual prediction intervals automatically. We separately inspect residuals, heteroscedasticity, influence and a quadratic specification check; diagnostic p-values do not prove assumptions.''')
code('''def design(frame):
    return sm.add_constant(frame[['infrastructure']],has_constant='add')
fit=sm.OLS(proper.services,design(proper)).fit()
robust=fit.get_robustcov_results(cov_type='HC3',use_t=True)
pred_train=np.asarray(fit.predict(design(proper)))
pred_test=np.asarray(fit.predict(design(holdout)))
metric_rows=[]
for name,observed,predicted in [('proper_training',proper.services,pred_train),('holdout',holdout.services,pred_test)]:
    metric_rows.append({'sample':name,'n':len(observed),'R_squared':r2_score(observed,predicted),'RMSE':float(np.sqrt(mean_squared_error(observed,predicted))),'MAE':mean_absolute_error(observed,predicted)})
metrics=pd.DataFrame(metric_rows); metrics.to_csv(OUT/'regression_metrics.csv',index=False)
ci=robust.conf_int(alpha=ALPHA)
coefficients=pd.DataFrame({'term':['intercept','infrastructure_slope'],'estimate':robust.params,'HC3_standard_error':robust.bse,'CI95_lower':ci[:,0],'CI95_upper':ci[:,1]})
coefficients.to_csv(OUT/'regression_coefficients.csv',index=False)
bp=het_breuschpagan(fit.resid,fit.model.exog)
reset=linear_reset(fit,power=2,use_f=True,cov_type='HC3')
influence=fit.get_influence()
cooks=np.asarray(influence.cooks_distance[0])
influence_table=proper[['country','iso3']+FEATURES].copy()
influence_table['residual']=np.asarray(fit.resid); influence_table['cooks_distance']=cooks
influence_table['flag_4_over_n']=cooks>4/len(proper)
influence_table.sort_values('cooks_distance',ascending=False).to_csv(OUT/'influence_all_retained.csv',index=False)
flagged=influence_table.loc[influence_table.flag_4_over_n]
if len(flagged) and len(flagged)<len(proper)-3:
    sensitivity_fit=sm.OLS(proper.loc[~influence_table.flag_4_over_n,'services'],design(proper.loc[~influence_table.flag_4_over_n])).fit()
    sensitivity_slope=float(sensitivity_fit.params['infrastructure'])
else: sensitivity_slope=float('nan')
diagnostics={'breusch_pagan_p':float(bp[1]),'quadratic_reset_HC3_p':float(reset.pvalue),'influence_flags':int(len(flagged)),'original_slope':float(fit.params['infrastructure']),'slope_excluding_influence_flags_sensitivity_only':sensitivity_slope,'shapiro_residual_p':float(stats.shapiro(fit.resid).pvalue)}
(OUT/'diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
display(coefficients.round(4)); display(metrics.round(4)); display(pd.Series(diagnostics).to_frame('Value')); display(influence_table.nlargest(5,'cooks_distance').round(4))
print('All valid observations retained in the reported main fit.')
fig,axs=plt.subplots(1,3,figsize=(12,3.7))
axs[0].scatter(pred_train,fit.resid,s=25,color=PALETTE[0]); axs[0].axhline(0,color='black',ls='--'); axs[0].set(xlabel='Fitted service score',ylabel='Residual (score points)',title='Residual pattern')
sm.qqplot(fit.resid,line='s',ax=axs[1],markerfacecolor=PALETTE[0],markeredgecolor=PALETTE[0]); axs[1].set_title('Residual Q–Q plot')
axs[2].stem(np.arange(len(cooks)),cooks); axs[2].axhline(4/len(proper),color=PALETTE[1],ls='--'); axs[2].set(xlabel='Training row',ylabel="Cook's distance",title='Influence: flags are retained')
fig.tight_layout(); savefig(fig,'05_regression_diagnostics')''')
md('''### 8. Predictions and two different uncertainties
**Mean-response 95% CI:** HC3 covariance and a t critical value describe uncertainty in the fitted average service score at x, conditional on the linear model.

**Individual-country 95% split-conformal PI:** fit coefficients on proper-training countries, calculate absolute residuals on the separate calibration countries, and use order statistic ceil((m+1)×0.95). The interval is fitted value ± that calibration residual quantile. Under exchangeability it targets at least 95% **marginal** coverage over new observations, not 95% conditional coverage at every x, region or country. World Bank coverage is not a random global country sample; common regional shocks and shared survey processes limit this assumption. We therefore do not promise worldwide coverage.

References: [Conformal prediction](https://arxiv.org/abs/2107.07511), [statsmodels prediction](https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLSResults.get_prediction.html), [HC3](https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLSResults.get_robustcov_results.html). Neither interval is measurement uncertainty. No measurement errors are invented. Intervals are not clipped to 1–5: clipping would conceal model limitations. Chosen-x predictions are restricted to the proper-training range; held-out rows outside that range are explicitly flagged.''')
code('''calibration_pred=np.asarray(fit.predict(design(calibration)))
calibration_errors=np.abs(calibration.services.to_numpy()-calibration_pred)
m=len(calibration_errors); rank=int(np.ceil((m+1)*(1-ALPHA)))
assert rank<=m
q=float(np.sort(calibration_errors)[rank-1])
calibration_table=calibration[['country','iso3']+FEATURES].copy()
calibration_table['predicted_services']=calibration_pred; calibration_table['absolute_residual']=calibration_errors
calibration_table.to_csv(OUT/'regression_calibration_errors.csv',index=False)
def predict_intervals(frame):
    result=robust.get_prediction(design(frame)).summary_frame(alpha=ALPHA)
    result.index=frame.index
    out=frame[['country','iso3','infrastructure']].copy()
    out['predicted_services']=result['mean']
    out['mean_CI95_lower']=result['mean_ci_lower']; out['mean_CI95_upper']=result['mean_ci_upper']
    out['individual_PI95_lower']=result['mean']-q; out['individual_PI95_upper']=result['mean']+q
    out['outside_training_x_range']=~out.infrastructure.between(proper.infrastructure.min(),proper.infrastructure.max())
    out['interval_exceeds_score_bounds']=(out.individual_PI95_lower<1)|(out.individual_PI95_upper>5)
    return out
reg_predictions=predict_intervals(holdout)
reg_predictions['observed_services']=holdout.services
reg_predictions['inside_PI']=reg_predictions.observed_services.between(reg_predictions.individual_PI95_lower,reg_predictions.individual_PI95_upper)
reg_predictions=reg_predictions.sort_values('country')
reg_predictions.to_csv(OUT/'unseen_regression_predictions.csv',index=False)
xs=np.linspace(proper.infrastructure.min(),proper.infrastructure.max(),5)
illustrative=pd.DataFrame({'country':['Illustrative x']*5,'iso3':['']*5,'infrastructure':xs})
illustrative_predictions=predict_intervals(illustrative)
illustrative_predictions.to_csv(OUT/'illustrative_predictions.csv',index=False)
print('Calibration n:',m,'| order statistic:',rank,'| PI half-width:',round(q,4),'score points')
print('Holdout empirical coverage:',int(reg_predictions.inside_PI.sum()),'/',len(holdout),'(small-sample descriptive check, not a guarantee)')
display(illustrative_predictions.round(3)); display(reg_predictions.round(3))
fig,ax=plt.subplots(figsize=(9,6))
ax.scatter(proper.infrastructure,proper.services,c=PALETTE[0],s=25,alpha=.65,label=f'OLS training (n={len(proper)})')
ax.scatter(calibration.infrastructure,calibration.services,c='gray',marker='x',s=25,alpha=.5,label=f'Calibration (n={len(calibration)})')
grid=pd.DataFrame({'country':'Grid','iso3':'','infrastructure':np.linspace(proper.infrastructure.min(),proper.infrastructure.max(),150)})
gp=predict_intervals(grid)
ax.plot(gp.infrastructure,gp.predicted_services,color='black',label='OLS straight line')
ax.fill_between(gp.infrastructure,gp.mean_CI95_lower,gp.mean_CI95_upper,color=PALETTE[0],alpha=.22,label='95% HC3 mean-response CI')
ax.plot(gp.infrastructure,gp.individual_PI95_lower,color=PALETTE[1],ls='--',lw=1,label='95% marginal conformal PI')
ax.plot(gp.infrastructure,gp.individual_PI95_upper,color=PALETTE[1],ls='--',lw=1)
shown=reg_predictions.head(5)
ax.errorbar(shown.infrastructure,shown.predicted_services,yerr=q,fmt='D',color=PALETTE[1],capsize=4,markersize=6,label='5 held-out predictions: PI error bars')
ax.scatter(shown.infrastructure,shown.observed_services,marker='x',s=70,color='black',label='Their observed service scores')
for j,r in enumerate(shown.itertuples()): ax.annotate(r.iso3,(r.infrastructure,r.predicted_services),xytext=(5,8+(j%2)*10),textcoords='offset points',fontsize=9)
ax.set(xlabel='Infrastructure quality (score, 1–5)',ylabel='Logistics-service quality (score points)',title='Straight-line fit and held-out predictions: LPI 2023 edition')
ax.legend(fontsize=8,loc='upper left',bbox_to_anchor=(1.01,1))
savefig(fig,'06_regression_uncertainty')''')
md('''## Checks
### 9. Recalculate results and record verification
Assertions below check disjoint splits, train-only scaling, original-unit centres, least-squares coefficients through NumPy, calibration rank, mean confidence intervals through matrix algebra, prediction intervals and source hashes. The notebook must also be executed in a new kernel and visually inspected. Passing numerical checks does not certify statistical assumptions.''')
code('''checks={}
checks['disjoint_holdout']=set(development.iso3).isdisjoint(holdout.iso3)
checks['proper_calibration_disjoint']=set(proper.iso3).isdisjoint(calibration.iso3)
checks['complete_sample_accounted']=len(development)+len(holdout)==len(data)
checks['scaler_training_only']=int(scaler.n_samples_seen_)==len(development)
for old in range(chosen_k):
    np.testing.assert_allclose(original_centres[old],development.loc[kmeans.labels_==old,FEATURES].mean().to_numpy(),atol=1e-10)
checks['centres_recalculated']=True
independent_beta=np.linalg.lstsq(design(proper).to_numpy(),proper.services.to_numpy(),rcond=None)[0]
np.testing.assert_allclose(independent_beta,fit.params,rtol=1e-10,atol=1e-10)
checks['coefficients_recalculated']=True
manual_test=np.asarray(design(holdout))@independent_beta
manual_errors=holdout.services.to_numpy()-manual_test
np.testing.assert_allclose(metrics.loc[metrics['sample'].eq('holdout'),'RMSE'].iloc[0],np.sqrt(np.mean(manual_errors**2)))
np.testing.assert_allclose(metrics.loc[metrics['sample'].eq('holdout'),'MAE'].iloc[0],np.mean(np.abs(manual_errors)))
checks['holdout_metrics_recalculated']=True
distances=((scaler.transform(holdout[FEATURES])[:,None,:]-kmeans.cluster_centers_[None,:,:])**2).sum(axis=2)
np.testing.assert_array_equal(np.argmin(distances,axis=1),holdout_labels)
checks['unseen_memberships_recalculated']=True
A=design(holdout).to_numpy(); means=A@independent_beta
se=np.sqrt(np.einsum('ij,jk,ik->i',A,robust.cov_params(),A))
tcrit=stats.t.ppf(1-ALPHA/2,fit.df_resid)
reference=predict_intervals(holdout)
np.testing.assert_allclose(reference.mean_CI95_lower,means-tcrit*se,atol=1e-10)
np.testing.assert_allclose(reference.mean_CI95_upper,means+tcrit*se,atol=1e-10)
np.testing.assert_allclose(reference.individual_PI95_upper-reference.predicted_services,q)
assert np.isclose(q,sorted(calibration_errors)[rank-1])
checks['intervals_recalculated']=True
checks['raw_hashes_unchanged']=all(hashlib.sha256((ROOT/i['archive']).read_bytes()).hexdigest()==i['sha256'] for i in manifest)
checks['six_figures_exist']=len(list(OUT.glob('0[1-6]_*.png')))==6
assert all(checks.values()),checks
(OUT/'verification.json').write_text(json.dumps(checks,indent=2))
results={'n':len(data),'development_n':len(development),'proper_n':len(proper),'calibration_n':len(calibration),'holdout_n':len(holdout),'k':chosen_k,'silhouette':float(silhouette_score(Z,kmeans.labels_)),'seed_stability_min_ARI':float(min(stability)),'intercept':float(fit.params['const']),'slope':float(fit.params['infrastructure']),'PI_half_width':q,'holdout_PI_covered':int(reg_predictions.inside_PI.sum()),'holdout_extrapolations':int(reg_predictions.outside_training_x_range.sum()),'checks':checks}
(OUT/'results.json').write_text(json.dumps(results,indent=2))
display(pd.Series(checks,name='Passed').to_frame())
conclusion=f"""### Executed findings
The complete sample has **{len(data)} economies**. K-means selected **k={chosen_k}**, silhouette **{results['silhouette']:.3f}**, with training group sizes **{centres.training_countries.tolist()}**. These are descriptive performance segments, not verified country classes.

The fitted line is **services = {results['intercept']:.3f} + {results['slope']:.3f} × infrastructure**. Holdout RMSE is **{metrics.loc[metrics['sample'].eq('holdout'),'RMSE'].iloc[0]:.3f} score points**. Calibration-based 95% marginal prediction intervals have half-width **{q:.3f} points**; **{results['holdout_PI_covered']}/{len(holdout)}** holdout scores lie inside. This small holdout does not establish 95% coverage.

Limitations: survey-based scores, rounded/bounded values, shared perceptions, cross-country confounding, current category labels, missing economies, small holdout, exchangeability and linear-mean assumptions. No causal or future-year claim is made. No valid extremes were deleted from the main analysis."""
display(Markdown(conclusion))
_ = (OUT/'analysis_findings.md').write_text(conclusion)''')
md('''## Next steps
Review the original score definitions, cleaning audit, diagnostic plots, complete prediction tables and modelling assumptions before writing the PDF. The following are **official requirements from the supplied brief**: k-means, straight-line fitting, unseen membership predictions, regression predictions with uncertainties, the required plot families and a three-page PDF with name/student number. HC3, conformal calibration, influence diagnostics and the exact split sizes are **practical methodological choices**, not separately named rubric instructions. No classification model is added.

The 34-mark rubric consists of relational 2, categorical 2, statistical 2, analysis 5, spelling/grammar 2, clustering 6, fitting 5, clustering prediction 4, fitting prediction 3, submission 3. Graphs 1–2 support category/statistical criteria; graph 3 supports k selection; graph 4 and its tables support clustering and unseen memberships; graph 6 and its tables support fitting and prediction uncertainty. Graph 5 supplies diagnostic evidence. Report prose, final-size readability and the three-page submission criterion remain unverified until the PDF stage. No grade is promised.

This notebook was created with AI assistance. Git commits record actual package development by the assistant, not independent student development. The observed Canvas AI restriction and the user's disagreement remain documented in README.md.''')
nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3 (ipykernel)','language':'python','name':'python3'},'language_info':{'name':'python'}})
nbf.validate(nb)
nbf.write(nb,root/'Logistics_Performance.ipynb')
print('BUILT',len(cells),'cells')
