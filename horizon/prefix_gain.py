"""Split exact cached loss reductions along the actual eight-continuation updates."""
from pathlib import Path
import torch
from prefix_overlap import root,values
from coverage_probe import load,sets
from verify import read,save,sha

@torch.no_grad()
def main():
    folder=Path('horizon/eight');index=folder/'resampled.csv';manifest=folder/'weights.csv'
    assert sha(index)=='0062fc77c576613548977e332217d5a6a990ccaf31bd496969da07901d23bc58'
    assert sha(manifest)=='fe1faa03a53c970a33ee789474451495af07f6f4cf799602f632c168f60c3501'
    choices={int(r['seed']):r for r in read(index)};heads={};details=[];summary=[]
    for row in read(manifest):
        if not row['arm'].endswith('_fwd'):continue
        f=Path(row['path']);assert sha(f)==row['sha256']
        heads[row['arm'].split('_')[0]]=torch.load(f,map_location='cpu',weights_only=True).double()
    assert set(heads)=={'orig','draw'}
    for pool in sets:
        for seed,k,_,d in load(pool):
            for tag,head in heads.items():
                selected=seed in choices
                ix=d['rep']==int(choices[seed][tag]) if selected else d['step']>=0
                rep=d['rep'][ix].long();n=len(rep);weights=torch.bincount(rep)[rep].double().reciprocal()
                weights=weights[:,None]/weights.sum();z=d['z'][ix].double();q=d['pos'][ix].double().log_softmax(-1)
                v=values(z,q,d['ids'][ix].long()-31744);low=v['low'].bool()
                old=z.log_softmax(-1);shift=d['h'][ix].double()@head.T;new=(old+shift).log_softmax(-1)
                linear=((q.exp()-old.exp())*shift).sum(-1);cost=(old.exp()*(old-new)).sum(-1)
                gain=(q.exp()*(new-old)).sum(-1)
                torch.testing.assert_close(gain,linear-cost,atol=1e-11,rtol=0)
                for name,sl in [('translation',slice(0,3)),('rotation',slice(3,6)),('grip',slice(6,7)),('all',slice(7))]:
                    for label,mask in [('low',low),('other',~low)]:
                        def avg(x):return float((weights*x*mask)[:,sl].sum(0).mean())
                        details.append(dict(pool=pool[0],tag=tag,seed=seed,task=k,frames=n,block=name,group=label,
                                            mass=avg(1.),kl=avg(v['fwd']),linear=avg(linear),cost=avg(cost),gain=avg(gain)))
    for pool in ('fit','probe'):
        for tag in heads:
            for block in ('translation','rotation','grip','all'):
                rows=[r for r in details if (r['pool'],r['tag'],r['block'])==(pool,tag,block)]
                assert len(rows)==16 and len({r['seed'] for r in rows})==8
                out=dict(pool=pool,tag=tag,block=block)
                for key in ('mass','kl','linear','cost','gain'):
                    for g in ('low','other'):out[g+'_'+key]=sum(r[key] for r in rows if r['group']==g)/8
                if block=='all':
                    if pool=='fit':assert abs(out['low_cost']+out['other_cost']-.006)<1e-6
                    print(out)
                summary.append(out)
    save(root/'gain_layouts.csv',details);save(root/'gain.csv',summary)

if __name__=='__main__':main()
