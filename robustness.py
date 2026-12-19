import os
os.environ['OMP_NUM_THREADS']='1'
import pandas as pd,numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import brier_score_loss
r=pd.read_csv('alloc_all.csv');m=pd.read_csv('months.csv',float_precision='round_trip')
w=pd.read_csv('windows.csv',float_precision='round_trip')
X=['DO3','DO2','DO1','BOD3','BOD2','BOD1','sin','cos']
def calc(tr,te):
 return HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=12,min_samples_leaf=25,l2_regularization=1,early_stopping=False,random_state=32).fit(tr[X],tr.event).predict_proba(te[X])[:,1]
a=m.dropna().copy();a.tm+=1
for j in [1,2,3]:
 h=m[['station','tm','DO','BOD']].copy();h.tm+=j
 a=a.merge(h.rename(columns={t:t+str(j) for t in ['DO','BOD']}),how='left',on=['station','tm'])
a=a.dropna(subset=['DO1','DO2','DO3','BOD1','BOD2','BOD3'])
a=a[a.tm.between(2025*12+1,2026*12+3)].copy()
a['month']=(a.tm-1)%12+1
a['sin']=np.sin(2*np.pi*a.month/12);a['cos']=np.cos(2*np.pi*a.month/12)
a['score']=calc(w[w.year<2024],a)
a=a[['station','tm','score']].merge(r[['station','tm','risk','event','onset']],how='left')
print('maxdiff',abs(a.risk-a.score).max())
a['selected']=a.groupby('tm').score.rank(ascending=False,method='first')<=np.ceil(.2*a.groupby('tm').score.transform('size'))
a.to_csv('history_only.csv',index=False)
print('history-only',len(a),a.selected.sum(),a[a.selected].event.isna().sum(),a[a.selected].event.sum())
for site,u in r.groupby('station'):
 r.loc[u.index,'LOSO']=calc(w[(w.year<2024)&(w.station!=site)],u)
r['select']=r.groupby('tm').LOSO.rank(ascending=False,method='first')<=np.ceil(.2*r.groupby('tm').LOSO.transform('size'))
print('LOSO events',r[r.select].event.sum(),r[r.select].onset.sum())
print('calibration',r.groupby(pd.cut(r.risk,[-.001,.1,.3,.5,.7,.9,1]),observed=True).agg({'risk':['size','mean'],'event':'mean'}))
r.to_csv('classifier_heldout.csv',index=False)
# Recompute the three-lag fits with lower and upper censoring substitutions on unchanged calendar keys.
u=pd.read_csv('samples.csv')
for value in [0,1]:
 # Replace only cells carrying a BDL flag
 cells=pd.read_csv('cells.csv');bdd=cells[(cells.type=='BOD')&cells.raw.str.contains('BDL',na=False)]
 keys=['station','year','month','slot']
 x=u.merge(bdd[keys].assign(flag=1),how='left',on=keys);x.loc[x.flag==1,'BOD']=value
 x['tm']=12*x.year+x.month;v=x.groupby(['station','tm']).BOD.mean().reset_index()
 z=w.drop(columns=['BOD','BOD1','BOD2','BOD3'])
 for j in range(4):z=z.merge(v.assign(tm=v.tm+j).rename(columns={'BOD':'BOD'+(str(j) if j else '')}),on=['station','tm'])
 tr=z[z.year<2024];te=z[z.year>=2025]
 pred=Ridge(1).fit(tr[X],tr.BOD).predict(te[X])
 print('BDL',value,len(te),abs(te.BOD1-te.BOD).mean(),abs(pred-te.BOD).mean())
s=w[~((w.station==10144)&(w.year==2023))]
s=s[~((s.station==10144)&(s.year==2024)&(s.month<=3))]
pred=calc(s[s.year<2024],r)
print('remove disputed year',r.event[pd.Series(pred).groupby(r.tm).rank(ascending=False,method='first')<=np.ceil(.2*r.groupby('tm').risk.transform('size'))].sum())
for region,v in r.groupby('state'):
 r.loc[v.index,'holdstate']=calc(w[(w.year<2024)&(w.state!=region)],v)
print('hold UP',r[r.state=='UP'].holdstate.mean(),r[r.state=='UP'].event.mean())
r.to_csv('classifier_heldout.csv',index=False)
