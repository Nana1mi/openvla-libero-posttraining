"""Marginalize a latent subgoal once per seven-token control, not once per token."""
from pathlib import Path
import itertools,math
import numpy as np
import torch
from verify import sha,save,read

@torch.no_grad()
def mix(a,b,ids):
    assert a.shape==b.shape and a.shape[:-1]==ids.shape and a.ndim==3
    assert ids.min()>=0 and ids.max()<a.shape[-1]
    logs=torch.stack([a,b],dim=2).log_softmax(-1)
    chosen=logs.gather(-1,ids.long()[:,:,None,None].expand(-1,-1,2,1)).squeeze(-1)
    prior=torch.zeros_like(chosen)
    prior[:,1:,:]=chosen[:,:-1,:].cumsum(1)
    posterior=prior.log_softmax(-1)
    packet=torch.logsumexp(logs+posterior[...,None],2)
    token=torch.logsumexp(logs,2)-math.log(2.)
    joint=torch.logsumexp(chosen.sum(1),1)-math.log(2.)
    actual=packet.gather(-1,ids.long()[...,None]).squeeze(-1).sum(1)
    tol=1e-10 if a.dtype==torch.float64 else 2e-4
    torch.testing.assert_close(actual,joint,atol=tol,rtol=1e-6)
    assert torch.isfinite(packet).all() and not packet.requires_grad
    return token,packet,posterior

def exhaustive():
    ids=torch.tensor(list(itertools.product(range(2),repeat=7)))
    # The two teachers prefer opposite constant sequences and react to the prefix.
    n=len(ids);a=torch.zeros((n,7,2),dtype=torch.float64);a[:,:,0]=3.
    a[:,1:,0]-=ids[:,:-1].double();b=-a
    tok,pkt,post=mix(a,b,ids)
    def prob(lp):return lp.exp().gather(-1,ids[...,None]).squeeze(-1).prod(-1)
    truth=.5*(prob(a.log_softmax(-1))+prob(b.log_softmax(-1)))
    torch.testing.assert_close(prob(pkt),truth,atol=1e-12,rtol=0)
    for lp in (pkt,tok):assert abs(float(prob(lp).sum())-1.)<1e-12
    torch.testing.assert_close(tok[:,0],pkt[:,0]);assert (prob(tok)-truth).abs().max()>.1
    for j in range(7):
        altered=ids.clone();altered[:,j:]=1-altered[:,j:]
        other=mix(a,b,altered)[1]
        torch.testing.assert_close(pkt[:,:j+1],other[:,:j+1],rtol=0,atol=0)
    torch.testing.assert_close(pkt,mix(b,a,ids)[1])
    torch.testing.assert_close(mix(a,a,ids)[1],a.log_softmax(-1))
    mix(a.float()*100,b.float()*100,ids)
    print('passed 128 paths: joint identity, total mass, causal prefix, swap, duplicate, extreme logits')

def stress():
    from coverage_probe import sets
    folder=Path('horizon/packet');folder.mkdir(exist_ok=True);rows=[]
    for tag,root,checksum in sets:
        assert sha(root/'manifest.csv')==checksum
        hashes={r['file']:r['sha256'] for r in read(root/'manifest.csv')}
        for path in sorted((root/'raw').glob('t*.npz')):
            assert sha(path)==hashes[str(path)]
            with np.load(path) as x:
                a,b=[torch.as_tensor(x[key]).double() for key in ('pos','neg')]
                ids=torch.as_tensor(x['ids']).long()-31744
                tok,pkt,post=mix(a,b,ids)
                tv=.5*(tok.exp()-pkt.exp()).abs().sum(-1)
                assert tv[:,0].max()<1e-12
                rows.append(dict(pool=tag,seed=int(x['seed']),frames=len(ids),tv=float(tv.mean()),
                                 xyz=float(tv[:,:3].mean()),rot=float(tv[:,3:6].mean()),grip=float(tv[:,6].mean()),
                                 final_confidence=float(post[:,6].exp().max(-1).values.mean())))
        sub=[r for r in rows if r['pool']==tag];assert len(sub)==8
        print(tag,sum(r['frames'] for r in sub),{k:np.mean([r[k] for r in sub]) for k in ('tv','xyz','rot','grip','final_confidence')})
    save(folder/'stress.csv',rows)

if __name__=='__main__':
    exhaustive();stress()
