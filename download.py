import subprocess,concurrent.futures,os
os.makedirs('data',exist_ok=True)
def dl(item):
 i,u=item
 p=f'data/{i}.xlsx'
 subprocess.run(['curl','-sSL','--retry','2','--max-time','50',u.strip(),'-o',p])
 print(p,os.stat(p).st_size,open(p,'rb').read(6))
with concurrent.futures.ThreadPoolExecutor(6) as ex:list(ex.map(dl,enumerate(open('sources.txt'))))
