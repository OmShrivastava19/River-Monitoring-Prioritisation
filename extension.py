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
w['b']=(w.maxBOD>3).astype(int)
w['new']=w.b*(w.peak<=3)
w['repeat']=w.b-w.new
w['eligible']=(w.peak<=3).astype(int)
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
for yr in range(2021,2026):
 tr=w[w.year<yr-1];cal=w[w.year==yr-1];z=w[w.year==yr if yr<2025 else w.year>=yr].copy()
 for key,target in [('boost','event'),('direct','new')]:
  z[key]=gb().fit(tr[X],tr[target]).predict_proba(z[X])[:,1]
 z['logit']=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(tr[X],tr.new).predict_proba(z[X])[:,1]
 for key,target in [('history','event'),('frequency','new')]:
  z[key]=z.station.map(cal.groupby('station')[target].mean()).fillna(cal[target].mean())
 for flag,key in [(1,'on'),(0,'again')]:
  t=tr[tr.eligible==flag]
  z[key]=gb().fit(t[X],t.b).predict_proba(z[X])[:,1]*(z.eligible==flag)
 keys=['boost','history','direct','logit','frequency','on']
 for alpha in [25,50,75,90]:
  key='mix'+str(alpha);keys.append(key);z[key]=(alpha*z.on+(100-alpha)*z.again)/100
 if yr==2025:
  z['delay']=gb().fit(tr[['DO3','DO2','BOD3','BOD2','sin','cos']],tr.event).predict_proba(z[['DO3','DO2','BOD3','BOD2','sin','cos']])[:,1]
  clean=tr[~((tr.station==10144)&(tr.year==2023))]
  z['omit']=gb().fit(clean[X],clean.event).predict_proba(z[X])[:,1]
  keys+=['delay','omit']
 for key in keys:
  q=z[key+'W']=z.groupby('tm')[key].transform(weights)
  out.append([yr,key,len(tr),len(z),z.event.sum(),z.b.sum(),z.new.sum(),q.sum(),q@z.event,q@z.new,q@z.repeat,q@z.state.eq('UP')])
  if yr!=2025:continue
  for target in ['event','new','repeat']:
   for L in [1,2,3,6]:
    interval.append([key,target,L,*block(((q-z.historyW if 'historyW' in z else q-z.groupby('tm').history.transform(weights))*z[target]).groupby(z.tm).sum(),z.groupby('tm')[target].sum(),L)])
  for target,s in [('new',z[z.eligible==1]),('repeat',z[z.eligible==0])]:
   stats.append([key,target,len(s),s.b.sum(),s[key].mean(),average_precision_score(s.b,s[key]),brier_score_loss(s.b,s[key])])
 if yr==2025:
  z.to_csv('decisions.csv',index=False)
  print(z[z.new==1].groupby('month').size(),z[z.new==1].station.nunique(),z[z.new==1].tm.nunique())
  print(z.groupby('state').agg({'station':'nunique','event':['size','sum'],'new':'sum','DO':['min','max'],'BOD':['min','max']}))
  print(pd.crosstab(z.loc[z.new==1,'boostW'],z.loc[z.new==1,'historyW']))
 for t in ['DO','BOD']:
  for lag in [1,2,3]:
   F=[t+str(i) for i in range(lag,0,-1)]+['sin','cos']
   for mode,f in [('full',tr)]+([('omit',clean)] if yr==2025 and lag==3 else []):
    model=Ridge(1).fit(f[F],f[t]);e=abs(model.predict(z[F])-z[t]);a=abs(z[t+'1']-z[t])
    u=np.sort(abs(model.predict(cal[F])-cal[t]))[int(np.ceil(.9*(len(cal)+1)))-1]
    forecast.append([yr,t,lag,mode,e.mean(),a.mean(),2*u,(e<=u).mean()]+(block((e-a).groupby(z.tm).sum(),z.groupby('tm').size()) if yr==2025 else [None]*3))
for name,rows,cols in [('policies',out,'year rule train n flags bod new slots hits crossings repeats UPslots'),('conditional',stats,'rule subgroup n hits mean_score AP Brier'),('ranges',interval,'rule target length difference low high'),('lagcheck',forecast,'year indicator lags fit MAE persistence width coverage delta low high')]:
 a=pd.DataFrame(rows,columns=cols.split());a.to_csv(name+'.csv',index=False)
 if name=='policies':print(a[(a.year==2025)|a.rule.isin(['boost','history','mix75'])].round(3).to_string(index=False))
cohort=w[w.year.between(2021,2025)].groupby('station').size()
for label,f in [('all',w),('fixed',w[w.station.isin(cohort[cohort==60].index)&w.year.between(2021,2025)])]:
 print(label,f.groupby('year').agg({'station':'nunique','event':['size','mean'],'b':'mean','new':'sum'}).round(3))
 f.groupby(['state','year']).agg({'station':'nunique','event':['size','sum','mean'],'b':'mean','new':'sum','DO':'mean','BOD':'mean'}).to_csv('annual_'+label+'.csv')
m['ym']=m.year*100+m.month
inv=rd('sites').merge(m.groupby('station').agg(first=('ym','min'),last=('ym','max'),DO_readings=('nDO','sum'),BOD_readings=('nBOD','sum')).reset_index()).merge(rd('geo').drop(columns='name'),how='left')
for label,f in [('paired',m.dropna()),('windows',w),('test_paired',m[m.year>=2025].dropna()),('test_windows',z)]:
 inv[label]=inv.station.map(f.station.value_counts()).fillna(0).astype(int)
inv.to_csv('inventory.csv',index=False)
# Lok Sabha 1949, 31 July 2025, Annexure I, BOD column (mg/L)
y=pd.DataFrame({'Palla':[3,6,None,4,4,5],'Nizammuddin':[39,52,48,38,37,40],'Okhla DS':[50,39,50,46,23,30],'Asgarpur':[64,72,70,56,38,44]},index=range(1,7))
y.index.name='month_2025';y.to_csv('yamuna.csv')
print('Yamuna',y.count().sum(),(y>3).sum().sum(),((y.shift()>3)&(y>3)).sum().sum(),((y.shift()<=3)&(y>3)).sum().sum())
def floor(g):
 k=int(np.ceil(.2*len(g)))
 q=pd.Series(0.,index=g.index)
 for _,r in g.groupby('state'):
  q.loc[r.sort_values(['boost','station'],ascending=[False,True]).index[0]]=1
 assert q.isin([0,1]).all()
 x=g.loc[q==0,'boost']
 q.loc[x.index]=((k-q.sum()+1-x.rank(method='min',ascending=False)).clip(lower=0)/x.groupby(x).transform('size')).clip(upper=1)
 return q
z['floorW']=pd.concat([floor(g) for _,g in z.groupby('tm')])
z.to_csv('decisions.csv',index=False)
print('floor',z.floorW.sum(),z.floorW@z.event,z.floorW@z.new,z.floorW@z.state.eq('UP'))
print(z.groupby(['year','month']).new.sum())
print('mean misses',sum((z.BOD<=3)&(z.b==1)))
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
plt.rcParams.update({'font.size':10,'ps.fonttype':42})
fig,ax=plt.subplots(figsize=(7.2,4.8))
s=z[z.station.isin(z[z.new==1].station)].copy()
s['mark']=1+s.b+s.new*(1+s.boostW+2*s.historyW)
mat=s.pivot(index='station',columns='tm',values='mark').fillna(0)
colors=['#777777','#f6f5ef','#c2d1df','#222222','#d55e00','#0072b2','#008567']
ax.imshow(mat,aspect='auto',cmap=ListedColormap(colors),vmin=0,vmax=6)
ax.set_xticks(range(15),list('JFMAMJJASONDJFM'))
ax.set_yticks(range(len(mat)),mat.index,fontsize=8)
ax.set_xticks(np.arange(.5,15),minor=True);ax.set_yticks(np.arange(.5,len(mat)),minor=True)
ax.grid(which='minor',color='white',lw=.8);ax.tick_params(which='both',length=0)
ax.set_ylabel('Station code');ax.axvline(11.5,c='#445566',lw=1)
ax.set_xlabel('2025                                      2026')
for j,row in enumerate(mat.values):
 for i,v in enumerate(row):
  if v>=3:ax.text(i,j,'–BHF'[int(v)-3],color='white',ha='center',va='center',weight='bold',fontsize=8)
ax.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,['No window','Below or at limit','Repeat','–  Neither','B  Boosting only','H  History only','F  Both rules'])],loc='center left',bbox_to_anchor=(1,.5),frameon=False,fontsize=9)
fig.tight_layout()
for ext in ('png','eps'):fig.savefig('Fig6.'+ext,dpi=500)
assert (z.new.sum(),z.repeat.sum(),z.boostW@z.new,z.historyW@z.new)==(28,221,16,23)
assert y.count().sum()==23 and (y>3).sum().sum()==22
z.groupby('state').agg(sites=('station','nunique'),windows=('event','size'),DO_min=('DO','min'),DO_mean=('DO','mean'),DO_max=('DO','max'),BOD_min=('BOD','min'),BOD_mean=('BOD','mean'),BOD_max=('BOD','max'),flags=('event','sum'),flag_fraction=('event','mean'),crossings=('new','sum'),boost_slots=('boostW','sum'),history_slots=('historyW','sum'),floor_slots=('floorW','sum')).to_csv('state_summary.csv')
