import pandas as pd,subprocess,json,concurrent.futures
def fetch(r):
 a=[]
 for kind in ['weather','flow']:
  url=('https://archive-api.open-meteo.com/v1/archive' if kind=='weather' else 'https://flood-api.open-meteo.com/v1/flood')+f'?latitude={r.lat}&longitude={r.lon}&start_date=2014-01-01&end_date=2026-03-31&daily='+('temperature_2m_mean,precipitation_sum&timezone=Asia%2FKolkata&models=era5' if kind=='weather' else 'river_discharge&cell_selection=nearest')
  f=f'data/{r.station}_{kind}.json'
  subprocess.run(['curl','-LsS','--retry','2','--max-time','55',url,'-o',f])
  v=json.load(open(f));print(r.station,kind,v.get('latitude'),v.get('longitude'),v.get('reason'))
  b=pd.DataFrame(v['daily']).set_index('time');a.append(b)
  open(f+'.url','w').write(url)
 a=pd.concat(a,axis=1);a['station']=r.station
 return a
with concurrent.futures.ThreadPoolExecutor(4) as pool:
 d=pd.concat(pool.map(fetch,pd.read_csv('geo.csv').itertuples()))
print(d.groupby('station').river_discharge.describe())
d.to_csv('daily.csv')
