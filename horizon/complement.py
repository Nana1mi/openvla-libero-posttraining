"""Two disjoint four-layout subsets of the same pool. No test outcomes used."""
from pathlib import Path
import numpy as np
import torch
import curve
from verify import read,save,sha
from match_drift import arms,traces

root=Path('horizon/complement')

def train():
    ck=root/'ck';ck.mkdir(exist_ok=True,parents=True)
    src=curve.root;curve.root=root
    assert sha(src/'selection.csv')=='35a4afe3972aace6d0f87e5c1e1b2ca029f197a5f5e76f7fd382925900946759'
    assert sha(src/'weights.csv')=='26757c7c61ab2b4ff79add9995754bc9387d4be3c205503fd4ab5f22cefc45c0'
    seq=curve.select();selection=read(root/'selection.csv');assert selection==read(src/'selection.csv')
    assert len(set(r['seed'] for r in selection))==len(seq)==8
    ref={r['arm']:r for r in read(src/'weights.csv')};metrics=[];heads={}
    for tag,start in [('A',0),('B',4)]:
        selected=selection[start:start+4]
        assert len({(r['phase'],r['task']) for r in selected})==4
        for arm in arms:
            mode=arm[:-1];name=tag+'_'+arm;path=ck/f'{name}.pt'
            batch={k:torch.tensor(np.concatenate([d[k] for d in seq[start:start+4]]),dtype=torch.float32)
                   for k in seq[0] if k!='pos' or mode not in ('sft','self')}
            batch['w']/=4
            if 'pos' not in batch:batch['pos']=batch['z']
            w,row=curve.train(batch,mode,name);row['replay_l2']=''
            if tag=='A':
                p=Path(ref[arm]['path']);assert sha(p)==ref[arm]['sha256']
                gpu=torch.load(p,map_location='cpu',weights_only=True)
                row['replay_l2']=float((gpu-w).norm()/gpu.norm());assert row['replay_l2']<.002
            if path.exists():torch.testing.assert_close(w,torch.load(path,map_location='cpu',weights_only=True),atol=0,rtol=0)
            else:
                tmp=path.with_suffix('.part');torch.save(w,tmp);tmp.replace(path)
            row.update(path=str(path),sha256=sha(path));metrics.append(row);heads[name]=w
    save(root/'updates.csv',metrics);return heads

@torch.no_grad()
def analyze(heads):
    # Inner product of mean-centered logit perturbations under the old conditional policy.
    names=list(heads);pairs=[('A_'+a,'B_'+a) for a in arms]
    pairs+=[(g+'_fwd4',g+'_'+a) for g in ('A','B') for a in arms if a!='fwd4']
    gram=torch.zeros(len(names),len(names),dtype=torch.float64);n=0
    for s,i,h,z in traces():
        p=z.log_softmax(-1).exp();d=torch.stack([h@w.T for w in heads.values()]).double()
        d=(d-(p*d).sum(-1,keepdim=True))*p.sqrt()
        mat=d.flatten(1);gram+=mat@mat.T/(len(h)*7);n+=1
    assert n==32;gram/=n;rows=[]
    for a,b in pairs:
        i=names.index(a);j=names.index(b);w=heads[a];v=heads[b]
        cosine=float((w*v).sum()/w.norm()/v.norm());fc=float(gram[i,j]/(gram[i,i]*gram[j,j]).sqrt())
        assert -1.000001<=fc<=1.000001
        rows.append(dict(left=a,right=b,cosine=cosine,pre_goal_fisher=fc));print(rows[-1],flush=True)
    save(root/'directions.csv',rows)

if __name__=='__main__':analyze(train())
