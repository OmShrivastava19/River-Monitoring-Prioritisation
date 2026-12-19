import pandas as pd,numpy as np,json
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.ticker import PercentFormatter
mpl.rcParams.update({'font.size':9,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#566476','ps.fonttype':42,'pdf.fonttype':42,'axes.titlelocation':'left','axes.titleweight':'bold','axes.titlesize':10})
o='#b74719';b='#005c83';g='#087c70';s='#52606f'
def save(i):
 for ext in ['png','eps']:plt.savefig(f'Fig{i}.'+ext,dpi=420,bbox_inches='tight',pad_inches=.06)
 plt.close()
r=pd.read_csv('alloc_all.csv');w=pd.read_csv('windows.csv');m=pd.read_csv('months.csv')
states=['Uttarakhand','Uttar Pradesh','Bihar','Jharkhand','West Bengal'];ab=['UK','UP','BH','JH','WB']
fig,(ax,ax2)=plt.subplots(2,1,figsize=(7,4.85),height_ratios=[2.9,1],layout='constrained')
geo=json.load(open('five_states.json'))
for k,name in zip(ab,states):
 z=geo[name];p=z['coordinates'];p=p if z['type']=='MultiPolygon' else [p]
 for part in p:
  ax.fill(*np.array(part[0]).T,color={'UP':'#f3b49a','WB':'#b8dfe2'}.get(k,'#e6ecef'),ec=s,lw=.55)
 h=r[r.state==k];pos={'UK':(80,30.1),'UP':(80.5,27.1),'BH':(85.65,25.86),'JH':(83,22.6),'WB':(90.7,23.4)}[k]
 ax.annotate(name+'\n'+str(h.event.sum())+' / '+str(len(h)),xy={'JH':(85.5,23.7),'WB':(88.4,23.6)}.get(k,pos),xytext=pos,ha='center',va='center',fontsize=8,arrowprops=dict(arrowstyle='-',lw=.8) if k in ['JH','WB'] else None)
ax.set_xlim(76.5,92.6);ax.set_ylim(21,31.8);ax.set_aspect(1.06);ax.set_xlabel('Longitude (°E)');ax.set_ylabel('Latitude (°N)');ax.set_title('a   Flagged months / evaluated station-months')
p=m.groupby('year').station.nunique();q=w.groupby('year').station.nunique()
ax2.bar(p.index,p.values,color='#bdd3df',label='Observed');ax2.bar(q.index,q.values,color=b,width=.48,label='Forecast eligible')
ax2.set_xticks(p.index,[str(i) if i%2==0 else '' for i in p.index]);ax2.set_yticks([0,50,100]);ax2.set_ylabel('Stations');ax2.set_ylim(0,130);ax2.legend(ncol=2,loc='upper left',frameon=False,fontsize=8);ax2.set_title('b   Annual station coverage')
save(1)
fig,axs=plt.subplots(2,1,figsize=(7,4.4),layout='constrained')
p=pd.read_csv('predictions.csv');p=p[p.year>=2025]
for ax,t in zip(axs,['DO','BOD']):
 x=p[p.target==t].groupby('tm')[['obs','LSTM','last','boost','season_ridge']].mean()
 for k,col,mark,name in [('obs','#202932','o','Observed'),('LSTM',o,'^','LSTM'),('last',s,'+','Persistence'),('boost',b,'s','Boosting'),('season_ridge',g,'D','Seasonal AR(3)')]:
  ax.plot(range(15),x[k],marker=mark,color=col,ms=4,lw=1.4 if k=='obs' else 1,ls='--' if k=='last' else '-')
 ax.axvspan(4.5,8.5,color='#e3f1eb',zorder=-1);ax.axvline(11.5,c=s,lw=.7,ls=':')
 ax.set_xticks(range(15),list('JFMAMJJASONDJFM'));ax.set_title(t+' (mg/L)');ax.set_xlim(-.35,14.35)
axs[0].legend(['Observed','LSTM','Persistence','Boosting','Seasonal AR(3)'],ncol=5,frameon=False,fontsize=8,loc='lower left',bbox_to_anchor=(.13,1))
axs[1].set_xlabel('2025                                                                            2026')
save(2)
fig,axs=plt.subplots(1,2,figsize=(7,3.05),layout='constrained',sharey=True)
x=pd.read_csv('scores.csv')
for t,ax in zip(['DO','BOD'],axs):
 y=x[(x.indicator==t)&~x.model.str.startswith('LOSO')]
 yy=np.arange(len(y))
 ax.hlines(yy,y.localScore,y.R2,color='#b8cbd1',lw=1.5);ax.scatter(y.localScore,yy,color=o,s=22,marker='D');ax.scatter(y.R2,yy,color=b,s=24)
 ax.axvline(0,color=s,ls=':',lw=.9);ax.set_xlim(-.6,1);ax.set_title(t);ax.set_yticks(yy,['Persistence','3-month mean','Annual lag','AR(3)','Seasonal AR(3)','Joint ridge','Random forest','Boosting','LSTM']);ax.set_xlabel('Reference score')
axs[0].invert_yaxis()
save(3)
fig,axs=plt.subplots(1,2,figsize=(7,3.15),layout='constrained')
d=pd.read_csv('priority.csv');d=d[d.area=='all']
for ax,col,title in zip(axs,['recall','onset_hits'],['a   All flagged months (249)','b   New crossings (28)']):
 for key,co,mark,lab in [('risk',b,'o','Boosting'),('peak',o,'s','Last peak'),('static',g,'^','2024 rate'),('uniform',s,'x','Uniform')]:
  h=d[d.rule==key];ax.plot(h.budget,h[col]/(28 if col=='onset_hits' else 1),marker=mark,label=lab,c=co,lw=1.4,ms=5,ls='--' if key=='static' else '-')
 ax.set_title(title);ax.set_ylim(0,1.04);ax.set_xticks([.1,.2,.3]);ax.xaxis.set_major_formatter(PercentFormatter(1));ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_xlabel('Monthly allocation');ax.grid(axis='y',color='#e4eaef');ax.set_axisbelow(True)
axs[0].set_ylabel('Share selected');axs[0].legend(loc='lower right',fontsize=7,ncol=2,frameon=False)
save(4)
fig,(ax,ax2)=plt.subplots(1,2,figsize=(7,3.1),layout='constrained')
v=r.groupby(pd.cut(r.risk,[-.001,.1,.3,.5,.7,.9,1]),observed=True).agg(x=('risk','mean'),y=('event','mean'),n=('event','size'))
ax.plot([0,1],[0,1],ls=':',color=s);ax.scatter(v.x,v.y,s=32,c=b)
for z in v.itertuples():ax.annotate(str(z.n),(z.x,z.y),xytext=(-4,7),textcoords='offset points',ha='center',fontsize=8)
ax.set_ylim(-.04,1.1);ax.set_xlabel('Mean predicted probability');ax.set_ylabel('Observed proportion');ax.set_title('a   Screening calibration')
iv=pd.read_csv('intervals.csv');iv=iv[(iv.model=='boost')&iv.group.isin(['all','JJAS','other'])]
for t,k,co in [('DO',-.1,b),('BOD',.1,o)]:
 x=iv[iv.indicator==t];ax2.scatter(np.arange(3)+k,x.coverage,label=t,c=co,marker='o' if k<0 else 'D')
ax2.axhline(.9,ls=':',color=s);ax2.set_xticks([0,1,2],['All','Jun–Sep','Other']);ax2.set_ylim(.84,.97);ax2.set_xlim(-.5,2.5);ax2.yaxis.set_major_formatter(PercentFormatter(1));ax2.set_title('b   Interval coverage');ax2.legend(ncol=2,loc='lower center',frameon=False)
save(5)
