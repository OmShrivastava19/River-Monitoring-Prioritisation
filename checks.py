import pandas as pd,numpy as np
a=pd.read_csv('months.csv')
q=pd.read_csv('report_extract.csv',parse_dates=['date']);q['year']=q.date.dt.year;q['month']=q.date.dt.month;q.BOD=q.BOD.replace('1(BDL)',.5).astype(float)
keys=['station','year','month']
g=q.groupby(keys).agg(do=('DO','mean'),bod=('BOD','mean'),count=('DO','size')).reset_index().merge(a,how='left')
for t in ['DO','BOD']:
 g[t+'_match']=np.isclose(g[t],g[t.lower()])
 print(t,g[t+'_match'].sum(),len(g),abs(g[t]-g[t.lower()]).max())
g.to_csv('overlap.csv',index=False)
v=pd.read_csv('rounds.csv').rename(columns={'round':'slot'});v.BOD=v.BOD.replace({'1(BDL)':'.5'}).astype(float)
z=v.merge(pd.read_csv('samples.csv'),on=['state','station','year','month','slot'],how='left')
for t in ['DO','BOD']:assert np.allclose(z[t+'_x'],z[t+'_y'],equal_nan=True)
print('2025-26 matched',z.dropna().shape)
print(g.loc[~(g.DO_match&g.BOD_match),['station','year','month','do','bod','DO','BOD','count','nDO','nBOD']].to_string(index=False))
q=pd.read_csv('report_extract.csv',parse_dates=['date']);q['year']=q.date.dt.year;q['month']=q.date.dt.month;q.BOD=q.BOD.replace('1(BDL)',1).astype(float)
g2=q.groupby(keys).agg(bod=('BOD','mean')).reset_index().merge(a)
print('BOD upper match',np.isclose(g2.bod,g2.BOD).sum())
