"""Offline rebuild. Uses the archived workbooks and weather series."""
import subprocess,sys,os,hashlib,csv
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
for row in csv.DictReader(open('sources.csv')):
 assert hashlib.sha256(Path('data/'+row['book']+'.xlsx').read_bytes()).hexdigest()==row['sha256']
for program in ['prep','model','analysis','robustness','checks','figures','extension','sensitivity']:
 print('Running',program,flush=True)
 with open(program+'.log','w') as output:subprocess.run([sys.executable,program+'.py'],check=True,stdout=output)
