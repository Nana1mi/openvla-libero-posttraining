import os, sys, torch, numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[1]; os.chdir(root); sys.path.insert(0,'horizon')
from emr2_common import *
labels=sys.argv[1:]
deltas={l: torch.load(ROOT/'weights'/(l+'.pt'),map_location='cpu',weights_only=True)['delta'].float() for l in labels}
rows=read(ROOT/'dev1_A'/'episodes.csv'); torch.set_num_threads(4)
acc={l:{'succ':{'kl':0.,'lr':0.,'n':0},'fail':{'kl':0.,'lr':0.,'n':0}} for l in labels}
for r in rows:
    ok=int(r['ok'])
    with np.load(Path(r['file']),allow_pickle=False) as z:
        h=torch.from_numpy(z['hidden']).float().reshape(-1,4096)
        zz=torch.from_numpy(z['logits']).float().reshape(-1,256)
        old=torch.from_numpy(z['old']).float().reshape(-1,256)
        ids=torch.from_numpy(z['ids'].reshape(-1)-LO).long()
    oldlp=old.log_softmax(-1); pick=oldlp.gather(1,ids[:,None]).squeeze(1)
    n=len(ids); key='succ' if ok else 'fail'
    for l in labels:
        p=(zz+h@deltas[l].T).log_softmax(-1)
        kl=float((oldlp.exp()*(oldlp-p)).sum(-1).mean())
        lr=float((p.gather(1,ids[:,None]).squeeze(1)-pick).mean())
        a=acc[l][key]; a['kl']+=kl*n; a['lr']+=lr*n; a['n']+=n
for l in labels:
    s=acc[l]['succ']; f=acc[l]['fail']
    print(l,'succ kl',round(s['kl']/s['n'],5),'logratio',round(s['lr']/s['n'],5),'fail kl',round(f['kl']/f['n'],5),'logratio',round(f['lr']/f['n'],5))
