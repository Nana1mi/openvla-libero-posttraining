"""CPU audit by explicit conditional score, without importing the trainer."""
from pathlib import Path
import numpy as np
import torch
from verify import read,save,sha
from replica_signal import compare

root=Path('horizon/pair_mass')
base=Path('horizon/risk_train/kitchen')
source=Path('horizon/expand/episodes.csv')
names=['grpo','adjacent','rank']


def gradient(p,ids,h,method):
    n=len(ids);i=np.arange(n)
    target=np.zeros_like(p)
    if method=='grpo':target[i,ids]=1
    else:
        if method=='rank':
            order=np.argsort(-p,axis=1,kind='stable')
            loc=(order==ids[:,None]).argmax(1)
        else:loc=ids
        for change in (-1,1):
            j=np.clip(loc+change,0,255)
            alt=order[i,j] if method=='rank' else j.copy()
            alt[6::7]=ids[6::7]
            denom=p[i,ids]+p[i,alt]
            target[i,ids]+=.5*p[i,ids]/denom
            target[i,alt]+=.5*p[i,alt]/denom
    np.testing.assert_allclose(target.sum(1),1.,atol=1e-12)
    assert (target[i,ids][6::7]==1).all()
    return ((target-p).T@h/n).ravel(),float(1-target[i,ids].mean())


def replay_first(arm, reference, recorded):
    from pair_mass import mass,partners
    from full_groups import prepare,full_episode
    data,_=prepare(read(source)[:32],4,full_episode)
    z,h,w,adv=[torch.as_tensor(data[k],dtype=torch.float32) for k in ('z','h','w','adv')]
    delta=torch.zeros(256,4096,requires_grad=True)
    lp=z.log_softmax(-1);q=(z+h@delta.T).log_softmax(-1)
    idx=data['ids'].astype(int)-31744;ids=torch.from_numpy(idx)
    if arm=='grpo':ratio=(q-lp).gather(-1,ids[...,None]).squeeze(-1).exp()
    else:
        other=torch.from_numpy(partners(data['z'].astype('d'),idx,arm))
        ratio=(mass(q,ids,other)-mass(lp,ids,other)).exp().mean(-1)
    loss=-(w*torch.minimum(ratio*adv[:,None],ratio.clamp(.8,1.2)*adv[:,None]).mean(1)).sum()
    trust=(w*(lp.exp()*(lp-q)).sum(-1).mean(1)).sum()
    (loss+.1*trust).backward()
    actual=-delta.grad.double().numpy().ravel()
    rel=np.linalg.norm(actual-reference)/np.linalg.norm(reference)
    norm32=delta.grad.norm().item();norm64=np.linalg.norm(actual)
    print(arm,'logged',recorded,'replay32',norm32,'replay64',norm64,'explicit64',np.linalg.norm(reference),'relative vector error',rel)
    assert abs(norm32-recorded)<1e-7 and abs(norm64-np.linalg.norm(reference))<1e-5 and rel<1e-5
    return dict(replay32=norm32,replay64=norm64,rel_error=rel)


def main():
    assert not torch.cuda.is_available()
    meta,=read(root/'inputs.csv')
    assert sha(source)==meta['source']=='c16b1d7b5bbc901da54eb67d0e230ebfcdb7afa4b2eec3cc0eb57d631e403794'
    assert meta['script']==sha(Path('horizon/pair_mass.py'))=='13c7868818fe1e59b4818016aecb58ff5d1e1240f37170e863a94c8c6f4db0d3'
    assert sha(base/'updates.csv')=='65921a12685475ed3ae2d8364bba5fa54a0a3cdcfe615ee5b3312562082e1c2e'
    assert sha(Path('horizon/full_groups.py'))==meta['loader'] and sha(Path('horizon/expand.py'))==meta['check']
    records=read(source)[:32];groups=read(root/'groups.csv')
    assert len(groups)==32
    updates=[a for a in read(base/'updates.csv') if a['arm']=='grpo']+read(root/'updates.csv')
    assert [a['arm'] for a in updates]==names
    heads={};acc={a:np.zeros(256*4096) for a in names};details=[];split=[]
    for row in updates:
        a=row['arm'];path=Path(row['path']);trace=(base if a=='grpo' else root)/(a+'_trace.csv')
        assert sha(path)==row['sha256'] and sha(trace)==row['trace']
        tr=read(trace);assert [int(v['step']) for v in tr]==list(range(65)) and int(row['frames'])==1651
        assert all(np.isfinite(float(v['loss'])) for v in tr)
        head=torch.load(path,map_location='cpu',weights_only=True).double().numpy()
        assert np.isfinite(head).all() and abs(np.linalg.norm(head)-float(row['norm']))<1e-5
        heads[a]=head
    for start in range(0,32,4):
        sub=records[start:start+4];seed=int(sub[0]['seed']);Y=np.array([int(r['ok']) for r in sub],float)
        adv=(Y-Y.mean())/(Y.std()+1e-8);V={a:[] for a in names}
        for rep,r in enumerate(sub):
            g=groups[start+rep];assert int(g['seed'])==int(r['seed'])==seed and int(g['rep'])==int(r['rep'])==rep
            assert abs(float(g['adv'])-adv[rep])<1e-10 and abs(float(g['weight'])-1/32)<1e-10
            path=Path(r['file']);assert sha(path)==r['sha256']
            with np.load(path,allow_pickle=False) as x:
                assert int(x['post'][-1].all())==Y[rep]
                h=x['hidden'].astype('d').reshape(-1,4096)
                z=x['logits'][::8].astype('d').reshape(-1,256)
                ids=x['ids'][::8].astype(int).ravel()-31744
            p=np.exp(z-z.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
            for a in names:
                v,mass=gradient(p,ids,h,a);V[a].append(v);acc[a]+=v*adv[rep]/32
                delta=h@heads[a].T
                kl=(np.log((p*np.exp(delta)).sum(1))-(p*delta).sum(1)).mean()
                q=p*np.exp(delta);q/=q.sum(1,keepdims=True)
                if a=='grpo':vanilla=q
                details.append(dict(arm=a,seed=seed,rep=rep,frames=len(ids)//7,kl=kl,redistributed=mass,
                                    tv_grpo=.5*abs(q-vanilla).sum(1).mean(),tv_old=.5*abs(q-p).sum(1).mean()))
        for a in names:
            mat=np.stack(V[a]);cos=compare(mat@mat.T,Y,'grpo')
            split.append(dict(arm=a,seed=seed,successes=int(Y.sum()),valid=len(cos),cosine=np.mean(cos) if cos else ''))
    summary=[]
    for row in updates:
        a=row['arm'];sub=[r for r in details if r['arm']==a];norm=np.linalg.norm(acc[a])
        audit=replay_first(a,acc[a],float(row['grad' if a!='grpo' else 'initial_gradient']))
        assert sum(v['frames'] for v in sub)==1651
        m={k:np.mean([r[k] for r in sub]) for k in ('kl','redistributed','tv_grpo','tv_old')}
        assert abs(m['kl']-float(row['kl']))<1e-6 and 0<m['kl']<.006001
        cos=[r['cosine'] for r in split if r['arm']==a and r['valid']];assert len(cos)==4
        summary.append(dict(arm=a,grad=norm,cos_grpo=acc[a]@acc['grpo']/norm/np.linalg.norm(acc['grpo']),
                            split_mean=np.mean(cos),eligible=len(cos),**m,**audit));print(summary[-1])
    for f,t in [('verified',details),('split',split),('summary',summary)]:
        path=root/(f+'.csv')
        if path.exists():assert read(path)==[{k:str(v) for k,v in r.items()} for r in t]
        else:save(path,t)


if __name__=='__main__':main()
