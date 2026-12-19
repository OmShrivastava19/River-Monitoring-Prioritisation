import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
a=pd.read_csv('predictions.csv')
r=pd.read_csv('risk.csv')
test=r[r.year>=2025].copy()
m=pd.read_csv('months.csv')
test['peak']=test.merge(m.assign(tm=m.tm+1)[['station','tm','maxBOD']],on=['station','tm'],suffixes=('','_last')).maxBOD_last.values
test['static']=test.station.map(r[r.year==2024].groupby('station').event.mean()).fillna(r[r.year==2024].event.mean())
test['onset']=(test['peak']<=3)&(test.event==1)
test['uniform']=1
met=[]; iv=[]; base=[];det=[]
for t,w in a.groupby('target'):
 x=w[w.year>=2025].copy();c=w[w.year==2024]
 for model in 'last avg annual AR3 season_ridge ridge RF boost LSTM LOSO_ridge LOSO_boost'.split():
  e=x[model]-x.obs
  y=x.obs-x.groupby('station').obs.transform('mean')
  z=x[model]-x.groupby('station')[model].transform('mean')
  met.append([t,model,e.abs().mean(),np.sqrt((e**2).mean()),1-e@e/((x.obs-x.obs.mean())**2).sum(),1-e@e/(y@y),y.corr(z),e.abs().groupby(x.station).mean().mean()])
  for label,sel in [('all',x.year>=2025),('JJAS',x.monsoon),('other',~x.monsoon),('UP',x.state=='UP'),('2026',x.year==2026),('2025',x.year==2025)]:
   base.append([t,model,label,sel.sum(),e[sel].abs().mean()])
  if model.startswith('LOSO'):continue
  q=np.sort(abs(c[model]-c.obs))[int(np.ceil(.9*(len(c)+1)))-1]
  for label,sel in [('all',x.year>=2025),('JJAS',x.monsoon),('other',~x.monsoon),('flagged',x.event==1),('unflagged',x.event==0)]:
   iv.append([t,model,label,sel.sum(),2*q,(abs(e[sel])<=q).mean()])
  if model in ['ridge','boost','LSTM']:
   x[model+'_lower']=x[model]-q;x[model+'_upper']=x[model]+q
 det.append(x)
pd.concat(det).to_csv('test_intervals.csv',index=False)
for name,cols,rows in [('scores','indicator model MAE RMSE R2 localScore centeredR macroMAE',met),('intervals','indicator model group N width coverage',iv),('subsets','indicator model group N MAE',base)]:
 f=pd.DataFrame(rows,columns=cols.split());f.to_csv(name+'.csv',index=False)
 if name=='scores':print(f.round(4).to_string(index=False))
print('previous month peak missing',test.peak.isna().sum())
def weights(x,budget):
 k=int(np.ceil(len(x)*budget))
 return ((k+1-x.rank(method='min',ascending=False)).clip(lower=0)/x.groupby(x).transform('size')).clip(upper=1)
alloc=[];compare=[]
for label,u in [('all',test),('UP',test[test.state=='UP']),('dual',test[test.nBOD==2])]:
 u=u.copy()
 print(label,len(u),u.event.sum(),u.onset.sum(),u.risk.mean(),roc_auc_score(u.event,u.risk),average_precision_score(u.event,u.risk),brier_score_loss(u.event,u.risk))
 for b in [.1,.2,.3]:
  for key in ['risk','peak','static','uniform','BOD1']:
   q=u.groupby('tm')[key].transform(lambda v:weights(v,b))
   u[key+'_w']=q
   alloc.append([label,b,key,len(q),q.sum(),u.event.sum(),q@u.event,q@u.event/u.event.sum(),q@u.event/q.sum(),u.onset.sum(),q@u.onset,u[key].mean(),roc_auc_score(u.event,u[key]),average_precision_score(u.event,u[key])])
  if b==.2:
   u.to_csv('alloc_'+label+'.csv',index=False)
   for ref in ['peak','static','BOD1','uniform']:
    g=((u.risk_w-u[ref+'_w'])*u.event).groupby(u.tm).sum().values
    n=u.groupby('tm').event.sum().values
    ids=(np.random.default_rng(32).integers(0,15,(10000,5,1))+np.arange(3)).reshape(10000,15)%15
    dif=g[ids].sum(axis=1)/n[ids].sum(axis=1)
    compare.append([label,ref,g.sum()/n.sum(),*np.quantile(dif,[.025,.975])])
h=pd.DataFrame(alloc,columns='area budget rule count slots events hits recall precision onsets onset_hits mean_score AUC AP'.split());h.to_csv('priority.csv',index=False)
print(h[(h.budget==.2)&(h.area!='dual')].round(3).to_string(index=False))
pd.DataFrame(compare,columns='area comparator delta lo hi'.split()).to_csv('priority_block.csv',index=False)
d=pd.read_csv('daily.csv',parse_dates=['time'])
d['tm']=12*d.time.dt.year+d.time.dt.month+1
cl=d.groupby(['station','tm']).agg(temp=('temperature_2m_mean','mean'),rain=('precipitation_sum','sum'),flow=('river_discharge','mean')).reset_index()
cl.flow=np.log1p(cl.flow)
w=pd.read_csv('windows.csv').merge(cl,on=['station','tm'])
w.to_csv('weather_windows.csv',index=False)
X=['DO3','DO2','DO1','BOD3','BOD2','BOD1','sin','cos']
hyd=[]
for label,g in [('six',w),('two',w[w.station.isin([1059,10144])])]:
 tr=g[g.year<2024];te=g[g.year>=2025]
 for t in ['DO','BOD']:
  for feat in [[],['temp'],['rain'],['temp','rain']]+([['flow'],['temp','rain','flow']] if label=='two' else []):
   x=X+feat
   z=make_pipeline(StandardScaler(),Ridge(1)).fit(tr[x],tr[t]).predict(te[x])
   hyd.append([label,t,'+'.join(feat) or 'base',len(tr),len(te),abs(z-te[t]).mean()])
pd.DataFrame(hyd,columns='sites target added training test MAE'.split()).to_csv('hydro.csv',index=False)
