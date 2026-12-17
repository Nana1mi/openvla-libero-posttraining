import os, sys, torch, numpy as np, csv
from pathlib import Path
root=Path(__file__).resolve().parents[1]; os.chdir(root)
from importlib import import_module
sys.path.insert(0,'horizon')
from emr2_common import *
labels=sys.argv[1:]
deltas={}
for l in labels:
    p=ROOT/'weights'/(l+'.pt')
    st=torch.load(p,map_location='cpu',weights_only=True)
    deltas[l]=st['delta'].float()
    print('loaded',l,'norm',float(st['delta'].norm()))
rows=read(ROOT/'dev1_A'/'episodes.csv')
assert len(rows)==24
torch.set_num_threads(4)
acc={l:dict(kl=0.,H=0.,change=0.,grip_change=0.,toks=0) for l in labels}
for ri,r in enumerate(rows):
    with np.load(Path(r['file']),allow_pickle=False) as z:
        h=torch.from_numpy(z['hidden']).float()  # [n,7,4096]
        zz=torch.from_numpy(z['logits']).float() # base logits
        old=torch.from_numpy(z['old']).float().log_softmax(-1).reshape(-1,256)
    n=h.shape[0]; h2=h.reshape(-1,4096); z2=zz.reshape(-1,256)
    old_top=old.argmax(-1)
    for l in labels:
        logits=z2 + h2 @ deltas[l].T
        p=logits.log_softmax(-1)
        kl=float((old.exp()*(old-p)).sum(-1).mean())
        H=float(-(p.exp()*p).sum(-1).mean())
        top=p.argmax(-1)
        ch=float((top!=old_top).float().mean())
        gc=float((top.reshape(-1,7)[:,6]!=old_top.reshape(-1,7)[:,6]).float().mean())
        a=acc[l]; a['kl']+=kl*n; a['H']+=H*n; a['change']+=ch*n; a['grip_change']+=gc*n; a['toks']+=n
    print('done',ri,r['seed'],flush=True)
for l in labels:
    a=acc[l]
    print(l,'kl',round(a['kl']/a['toks'],6),'H',round(a['H']/a['toks'],4),'top1_change',round(a['change']/a['toks'],4),'grip_change',round(a['grip_change']/a['toks'],4))
