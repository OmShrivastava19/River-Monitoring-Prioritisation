import openpyxl as xl, pandas as pd, numpy as np,re,hashlib
rows=[]; info=[]
for i in range(14):
 src=f'data/{i}.xlsx'
 info.append([i,open('sources.txt').read().splitlines()[i],hashlib.sha256(open(src,'rb').read()).hexdigest()])
 w=xl.load_workbook(src,data_only=True)
 for j,s in enumerate(w):
  if 'stretch' in s.title.lower():continue
  y=int(s.title.strip()[-4:]);t='BOD' if i<5 or i>=12 else 'DO'
  state=['UK','UP','BH','JH','WB'][i%5 if i<10 else j]
  for rn,r in enumerate(s.values,1):
   code=str(r[1 if i<10 else 0]).strip()
   if not code.isdigit() or not r[2] or int(code)<100:continue
   for k,val in enumerate(r[3:9 if y==2026 else 27]):
    if val is None or str(val).strip() in ['','-']:continue
    rows.append([int(code),state,str(r[2]).strip(),y,k//2+1,k%2+1,t,str(val).strip(),i,s.title,rn,xl.utils.get_column_letter(4+k)])
d=pd.DataFrame(rows,columns='station state name year month slot type raw book sheet row column'.split())
pd.DataFrame(info,columns=['book','URL','sha256']).to_csv('sources.csv',index=False)
d.to_csv('cells.csv',index=False)
