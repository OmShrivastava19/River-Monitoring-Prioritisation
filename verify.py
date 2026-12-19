"""Check published counts and principal comparisons after running run.py."""
import pandas as pd
import numpy as np
r=pd.read_csv('risk.csv').query('year >= 2025')
assert not r.duplicated(['station','tm']).any()
assert len(r)==1524 and r.station.nunique()==103 and r.event.sum()==249
assert (r.minDO<5).sum()==0 and (r.maxBOD>3).sum()==249
assert r.query("state=='UP'").event.sum()==248
p=pd.read_csv('priority.csv').query("area=='all' and budget==0.2").set_index('rule')
np.testing.assert_allclose(p.loc[['risk','static'],['slots','hits','onsets','onset_hits']],[[310,223,28,16],[310,221,28,23]])
a=pd.read_csv('scores.csv')
for t,model in [('BOD','last'),('DO','season_ridge')]:
 g=a[(a.indicator==t)&~a.model.str.startswith('LOSO')]
 assert g.loc[g.MAE.idxmin(),'model']==model
v=pd.read_csv('overlap.csv')
assert len(v)==165 and v.DO_match.sum()==153 and v.BOD_match.sum()==150
print('Key results verified')
p=pd.read_csv('policies.csv').query('year==2025').set_index('rule')
np.testing.assert_allclose(p.loc[['boost','history','on'],['hits','crossings','repeats']],[[223,16,207],[221,23,198],[24,24,0]])
s=pd.read_csv('state_summary.csv')
assert s.windows.sum()==1524 and s.crossings.sum()==28
assert len(pd.read_csv('inventory.csv'))==112
v=pd.read_csv('decisions.csv')
np.testing.assert_allclose([v.floorW.sum(),v.floorW@v.event,v.floorW@v.new],[310,194.5,10.5])
y=pd.read_csv('yamuna.csv',index_col=0)
assert ((y.shift()>3)&(y>3)).sum().sum()==17
assert ((y.shift()<=3)&(y>3)).sum().sum()==1
print('Extended analyses verified')
s=pd.read_csv('sensitivity.csv')
for key,values in [('boost',[15,16,17,19]),('history',[23,23,21,21]),('conditionalLR',[10,10,15,16]),('conditionalGB',[23,24,24,27])]:
 a=s[s.rule==key]
 np.testing.assert_allclose(a.crossings,values)
 np.testing.assert_allclose(a['new'],[31,28,28,28])
 np.testing.assert_allclose(a['flags'],[275,249,230,193])
assert len(pd.read_csv('sensitivity_predictions.csv'))==6096
print('Sensitivity checks passed')
