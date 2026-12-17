import numpy as np, csv
from pathlib import Path
root=Path(__file__).resolve().parents[2] / 'oneshot'
with open(root/'p1B'/'episodes.csv') as f: rows=list(csv.DictReader(f))
r=[x for x in rows if x['seed']=='191100'][0]
with np.load(r['file'],allow_pickle=False) as z: s=z['states']
print('shape',s.shape,'time first5',s[:5,0])
q=s[:,1:]
sd=q.std(0); print('sd min/max',sd.min(),sd.max())
idx=np.argsort(sd)
print('smallest sd dims',[(int(i),round(float(sd[i]),5),round(float(q[:,i].mean()),3)) for i in idx[:15]])
print('largest sd dims',[(int(i),round(float(sd[i]),3),round(float(q[:,i].mean()),3)) for i in idx[-15:]])
print('qpos part std',np.round(sd[:61],3))
print('qvel part std',np.round(sd[61:],3))
