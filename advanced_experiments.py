# AI-assisted extension; 2008–2011 is a previously inspected test period.
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, json
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error as mae, mean_squared_error, r2_score
out=Path('extension_results');out.mkdir(exist_ok=True)
panel=pd.read_csv('data/fertility_model_dataset.csv').sort_values(['year','Country Code']).reset_index(drop=True)
train=panel[panel.year<=2007].copy();test=panel[panel.year>=2008].copy()
assert (len(train),len(test))==(2894,788) and not panel.duplicated(['Country Code','year']).any()
f=['lag_1','lag_2','lag_3','delta_1','trend_3']; y=train.fertility; yt=test.fertility
folds=[(np.flatnonzero(train.year<yr),np.flatnonzero(train.year==yr)) for yr in (2003,2005,2007)]
assert all(train.iloc[a].year.max()<train.iloc[b].year.min() for a,b in folds)
ridge=make_pipeline(StandardScaler(),Ridge(alpha=1)); alphas={'ridge__alpha':[.0001,.001,.01,.1,1,10,100]}
specs={'Ridge':(ridge,alphas),'Random Forest':(RandomForestRegressor(n_estimators=200,random_state=42,n_jobs=1),{'max_depth':[5,10,None],'min_samples_leaf':[2,6]}),'Histogram Gradient Boosting':(HistGradientBoostingRegressor(max_iter=160,learning_rate=.05,max_leaf_nodes=15,random_state=42),{'max_iter':[100,160],'learning_rate':[.05,.1],'max_leaf_nodes':[7,15]})}
rows=[]; fitted={}; tuning=[]; ablation=[]
def add(name,cv,est=None,fs=f,fun=None):
    rows.append({'method':name,'CV_MAE':float(cv)});fitted[name]=(est,fs,fun)
for name,fun in [('Persistence',lambda d:d.lag_1.to_numpy()),('Linear extrapolation',lambda d:(d.lag_1+d.delta_1).to_numpy())]:
    add(name,np.mean([mae(y.iloc[b],fun(train.iloc[b])) for _,b in folds]),fun=fun)
for name,(est,grid) in specs.items():
    base=-cross_val_score(est,train[f],y,cv=folds,scoring='neg_mean_absolute_error',n_jobs=1).mean()
    search=GridSearchCV(est,grid,cv=folds,scoring='neg_mean_absolute_error',n_jobs=1).fit(train[f],y)
    tuning.append({'model':name,'reference_CV_MAE':base,'tuned_CV_MAE':-search.best_score_,'best_parameters':json.dumps(search.best_params_)})
    add(name+' tuned',-search.best_score_,search.best_estimator_);print(tuning[-1],flush=True)
for label,fs in [('Lag 1 only',['lag_1']),('Three lags',f[:3]),('All five',f)]:
    search=GridSearchCV(ridge,alphas,cv=folds,scoring='neg_mean_absolute_error',n_jobs=1).fit(train[fs],y)
    ablation.append({'features':label,'CV_MAE':-search.best_score_,'alpha':search.best_params_['ridge__alpha']})
    if label!='All five':add('Ridge '+label,-search.best_score_,search.best_estimator_,fs)
# Selection is frozen using CV only, before evaluating the previously seen test period.
selected=min(rows,key=lambda r:r['CV_MAE'])['method']
for r in rows:
    est,fs,fun=fitted[r['method']]; pred=fun(test) if fun else est.predict(test[fs]); ptrain=fun(train) if fun else est.predict(train[fs])
    r.update(train_MAE=mae(y,ptrain),test_MAE=mae(yt,pred),test_RMSE=np.sqrt(mean_squared_error(yt,pred)),test_R2=r2_score(yt,pred))
    if r['method']==selected:best_pred=pred
scores=pd.DataFrame(rows).sort_values('CV_MAE');scores.to_csv(out/'extended_comparison.csv',index=False)
pd.DataFrame(tuning).to_csv(out/'tuning.csv',index=False);pd.DataFrame(ablation).to_csv(out/'ablation.csv',index=False)
preds=test[['Country Code','year','fertility']].copy();preds['prediction']=best_pred;preds['residual']=preds.fertility-preds.prediction;preds.to_csv(out/'selected_predictions.csv',index=False)
years=preds.groupby('year').apply(lambda d:pd.Series({'n':len(d),'MAE':np.abs(d.residual).mean(),'RMSE':np.sqrt(np.mean(d.residual**2)),'mean_residual':d.residual.mean()}),include_groups=False).reset_index();years.to_csv(out/'yearly_errors.csv',index=False)
fig,ax=plt.subplots(figsize=(8,4));ax.barh(scores.method[::-1],scores.CV_MAE[::-1]);ax.set(xlabel='Mean validation MAE (births per woman)',title='Chronological validation comparison');fig.tight_layout();fig.savefig(out/'validation_comparison.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4));ax.scatter(preds.prediction,preds.residual,s=10,alpha=.5);ax.axhline(0,color='black',linestyle='--');ax.set(xlabel='Predicted fertility (births per woman)',ylabel='Observed minus predicted',title='Retrospective residuals: '+selected);fig.tight_layout();fig.savefig(out/'residuals.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(7,3.5));ax.plot(years.year,years.MAE,marker='o');ax.set(xticks=years.year,xlabel='Evaluation year',ylabel='MAE (births per woman)',title='Retrospective error by year');fig.tight_layout();fig.savefig(out/'yearly_mae.png',dpi=180);plt.close(fig)
print(scores.to_string(index=False));print(pd.DataFrame(ablation));print(years);print('Largest absolute residual:',preds.loc[preds.residual.abs().idxmax()].to_dict());(out/'selected_model.txt').write_text(selected+'\n')
