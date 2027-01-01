"""NL_B of the published S-boxes and of the 300 batch S-boxes -> nlb.json."""
import os,sys,json,glob,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); ROOT=H+'/../..'
from random_ref import nb
T={os.path.basename(p)[:-5]:nb(np.array(json.load(open(p,encoding='utf-8'))['sbox']))[0] for p in glob.glob(ROOT+'/external/sboxes/*.json')}
pub=[v for k,v in T.items() if k not in('freyre2020_symmetry','said2026_scirep_s2')]; assert len(pub)==14
b=[nb(np.array(json.loads(l)['constrained']['final']))[0] for l in open(ROOT+'/results/v2/batch.jsonl')]
json.dump(dict(table=T,published=pub,batch=b),open(H+'/nlb.json','w')); print(len(b),sum(b)/len(b),min(b),max(b),'above 109.25:',sum(x>109.25 for x in b),'published 108-109:',sum(108<=x<=109 for x in pub))
