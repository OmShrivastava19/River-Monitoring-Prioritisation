import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import pandas as pd,numpy as np
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from neural import fit
d=pd.read_csv('cells.csv')
d=d[d.station.isin(d.loc[d.year==2025,'station'].unique())].copy()
print('codes',d.station.nunique())
d['v']=pd.to_numeric(d.raw,errors='coerce')
mask=d.raw.str.contains('BDL',na=False)
d.loc[mask,'v']=pd.to_numeric(d[mask].raw.str.split('(').str[0])/2
print('censored',d[mask].groupby('type').size())
d=d.dropna(subset=['v'])
print(d.groupby('type').v.describe())
d.sort_values('year').drop_duplicates('station',keep='last')[['station','state','name']].to_csv('sites.csv',index=False)
u=d.pivot(index=['state','station','year','month','slot'],columns='type',values='v').reset_index()
u.to_csv('samples.csv',index=False)
print(u.shape,u.dropna().shape)
a=u.groupby(['state','station','year','month']).agg(DO=('DO','mean'),BOD=('BOD','mean'),nDO=('DO','count'),nBOD=('BOD','count'),minDO=('DO','min'),maxBOD=('BOD','max')).reset_index()
a['tm']=12*a.year+a.month
a['monsoon']=a.month.between(6,9)
a['sin']=np.sin(2*np.pi*a.month/12);a['cos']=np.cos(2*np.pi*a.month/12)
a.to_csv('months.csv',index=False)
print('months',len(a),a.dropna().shape,a.groupby('year').station.nunique())
a=a.dropna().copy()
for j in [1,2,3,12]:
 h=a[['station','tm','DO','BOD']].copy();h.tm+=j
 a=a.merge(h.rename(columns={t:t+str(j) for t in ['DO','BOD']}),how='left',on=['station','tm'])
a=a.dropna(subset=['DO1','DO2','DO3']).reset_index(drop=True)
a['event']=((a.minDO<5)|(a.maxBOD>3)).astype(int)
a['period']=np.select([a.year<2024,a.year==2024],['train','cal'],default='test')
a.to_csv('windows.csv',index=False)
print(a.groupby('period').agg({'event':['size','sum'],'station':'nunique'}),flush=True)
tr=a[a.period=='train'];te=a[a.period!='train'].copy()
X=['DO3','DO2','DO1','BOD3','BOD2','BOD1','sin','cos']
def gb():return HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=12,min_samples_leaf=25,l2_regularization=1,early_stopping=False,random_state=32)
out=[]
for t in ['DO','BOD']:
 y=tr[t].values;lags=[t+str(j) for j in [3,2,1]]
 w=te.copy();w['target']=t;w['obs']=te[t]
 w['last']=te[t+'1'];w['avg']=te[lags].mean(axis=1)
 w['annual']=te[t+'12'].fillna(w['last'])
 for m,est in [('ridge',Ridge(1)),('RF',RandomForestRegressor(n_estimators=150,min_samples_leaf=5,random_state=32,n_jobs=1)),('boost',gb())]:
  w[m]=est.fit(tr[X],y).predict(te[X])
 mu=y.mean();sd=y.std()
 w['LSTM']=np.mean([fit((tr[lags].values-mu)/sd,(y-mu)/sd,(te[lags].values-mu)/sd,i) for i in range(5)],axis=0)*sd+mu
 w['AR3']=Ridge(1).fit(tr[lags],y).predict(te[lags])
 w['season_ridge']=Ridge(1).fit(tr[lags+['sin','cos']],y).predict(te[lags+['sin','cos']])
 print(t,'LOSO',flush=True)
 for site,g in w[w.year>=2025].groupby('station'):
  f=tr[tr.station!=site]
  for m,est in [('LOSO_ridge',Ridge(1)),('LOSO_boost',gb())]:
   w.loc[g.index,m]=est.fit(f[X],f[t]).predict(g[X])
 out.append(w)
 pd.concat(out).to_csv('predictions.csv',index=False)
te['risk']=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=12,min_samples_leaf=25,l2_regularization=1,early_stopping=False,random_state=32).fit(tr[X],tr.event).predict_proba(te[X])[:,1]
te['prior']=((te.DO1<5)|(te.BOD1>3)).astype(int)
te.to_csv('risk.csv',index=False)
