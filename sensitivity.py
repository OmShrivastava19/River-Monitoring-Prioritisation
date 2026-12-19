import os
os.environ['OMP_NUM_THREADS']=os.environ['OPENBLAS_NUM_THREADS']='1'
import pandas as pd,numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier as GB
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score,brier_score_loss
rd=lambda f:pd.read_csv(f+'.csv',float_precision='round_trip')
m=rd('months')
w=rd('windows').merge(m.assign(tm=m.tm+1)[['station','tm','maxBOD']].rename(columns={'maxBOD':'peak'}))
X='DO3 DO2 DO1 BOD3 BOD2 BOD1 sin cos'.split()
def gb():return GB(max_iter=80,max_leaf_nodes=12,min_samples_leaf=25,l2_regularization=1,early_stopping=False,random_state=32)
def weights(x):
 k=int(np.ceil(len(x)*.2))
 return ((k+1-x.rank(method='min',ascending=False)).clip(lower=0)/x.groupby(x).transform('size')).clip(upper=1)
def block(g,n,L=3):
 ix=(np.random.default_rng(32).integers(0,15,(10000,(14+L)//L,1))+np.arange(L)).reshape(10000,-1)[:,:15]%15
 a,b=g.values[ix].sum(1),n.values[ix].sum(1)
 return [g.sum()/n.sum(),*np.quantile(a[b>0]/b[b>0],[.025,.975])]
out=[];stats=[];interval=[];forecast=[]
records=[]
for cutoff in [2.9,3.,3.1,3.2]:
 w['bod']=(w.maxBOD>cutoff).astype(int)
 w['eligible']=w.peak<=cutoff
 w['flag']=((w.minDO<5)|(w.bod==1)).astype(int)
 w['cross']=w.bod*w.eligible
 tr=w[w.year<2024];cal=w[w.year==2024];z=w[w.year>=2025].copy()
 assert (z.flag==z.bod).all()
 z['history']=z.station.map(cal.groupby('station').flag.mean()).fillna(cal.flag.mean())
 for key,f in [('boost',tr),('updated',w[w.year<2025])]:
  z[key]=gb().fit(f[X],f.flag).predict_proba(z[X])[:,1]
 t=tr[tr.eligible]
 for key,model in [('conditionalGB',gb()),('conditionalLR',make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)))]:
  z[key]=model.fit(t[X],t.bod).predict_proba(z[X])[:,1]*z.eligible
 z['restrictedHistory']=z.history.where(z.eligible,-1)
 for key in ['history','boost','updated','conditionalGB','conditionalLR','restrictedHistory']:
  q=z[key+'W']=z.groupby('tm')[key].transform(weights)
  assert np.isclose(q.sum(),310)
  if key.startswith(('conditional','restricted')):assert q@(~z.eligible)==0
  a=z[z.eligible]
  out.append([cutoff,key,z.bod.sum(),z.cross.sum(),q@z.bod,q@z.cross,q@(z.bod-z.cross),q@z.state.eq('UP'),len(a),average_precision_score(a.bod,a[key]),brier_score_loss(a.bod,a[key]),*block(((q-z.historyW)*z.cross).groupby(z.tm).sum(),z.groupby('tm').cross.sum())])
 z['cutoff']=cutoff;records.append(z)
pd.concat(records).to_csv('sensitivity_predictions.csv',index=False)
df=pd.DataFrame(out,columns='cutoff rule flags new selected crossings repeats UPslots eligible AP Brier diff low high'.split())
df.to_csv('sensitivity.csv',index=False)
print(df.round(3).to_string(index=False))
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
u=rd('policies').query('year==2025').set_index('rule').loc[['history','boost','frequency','logit','direct','on','mix25','mix50','mix75','mix90'],['repeats','crossings','UPslots']]
for k in ['conditionalLR','restrictedHistory']:
 u.loc[k]=df[(df.cutoff==3)&(df.rule==k)].iloc[0][u.columns]
u['x']=100*u.repeats/221;u['y']=100*u.crossings/28;u['outside']=100*(310-u.UPslots)/310
u.to_csv('tradeoff.csv')
fig,(a,b)=plt.subplots(1,2,figsize=(7.5,3.8),layout='constrained',gridspec_kw={'width_ratios':[1.4,1]})
for ax in [a,b]:
 ax.grid(color='#e4e7eb',lw=.6);ax.set_axisbelow(True)
 sc=ax.scatter(u.x,u.y,c=u.outside,cmap='viridis',vmin=0,vmax=100,s=45,edgecolor='k',lw=.5)
 ax.set_xlabel('Repeat recall (%)')
a.set(xlim=(-6,105),ylim=(-3,103),ylabel='New crossing recall (%)',title='a   All rankings')
b.set(xlim=(86,98),ylim=(48,87),title='b   High repeat recall')
for ax,items in [(a,{'restrictedHistory':('Restricted history',5,7),'on':('Conditional GB',6,-2),'direct':('Direct GB',6,-11),'logit':('Direct LR',5,1),'conditionalLR':('Conditional LR',6,0),'frequency':('Crossing rate',-25,-14),'mix90':('α = 0.90',-40,-8)}),(b,{'history':('History',5,-3),'boost':('Boosting',-43,5),'mix75':('α = 0.75',4,2),'mix25':('0.25',1,-12),'mix50':('0.50',-23,-9)})]:
 for k,(name,x,y) in items.items():ax.annotate(name,(u.loc[k,'x'],u.loc[k,'y']),xytext=(x,y),textcoords='offset points',fontsize=8)
a.add_patch(plt.Rectangle((86,48),12,39,fill=False,ls='--',ec='#777'))
fig.colorbar(sc,ax=[a,b],location='bottom',aspect=45,shrink=.8,label='Share of follow-up slots outside Uttar Pradesh (%)')
for ext in ('png','eps'):fig.savefig('Fig7.'+ext,dpi=450)
