"""CPU-only verification; no imports from rollout or training code."""
import csv, hashlib, math, sys
from pathlib import Path
import numpy as np

rep = ['base','sft','opsd','soft_success','route','grpo']
curve = ['base']+[f'{m}{n}' for n in (1,4,8) for m in ('sft','rev','fwd')]+['teacher4','self4']
transfer=['base','opsd','late_opsd','early_opsd','sft','late_sft','early_sft']
panels = {'rep': (94100, rep), 'curve': (95100, curve), 'transfer': (96100, transfer)}

def read(path):
    with path.open() as f: return list(csv.DictReader(f))

def save(path, rows):
    part=path.with_suffix('.tmp')
    with part.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    part.replace(path)

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def compare(groups):
    # Exact conditional distribution of a stratified pairs bootstrap, for equal task weights.
    pmf={0:1.};w=l=n=0
    for g in groups:
        counts={k:g.count(k) for k in (-1,0,1)}
        w+=counts[1];l+=counts[-1];n+=len(g)
        for _ in g:
            out={}
            for x,p in pmf.items():
                for d,c in counts.items():
                    if c:out[x+d]=out.get(x+d,0.)+p*c/len(g)
            pmf=out
    def quantile(q):
        acc=0.
        for x,p in sorted(pmf.items()):
            acc+=p
            if acc>=q:return x/n
    assert abs(sum(pmf.values())-1.)<1e-8
    p=min(1.,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
    return dict(n=n,wins=w,losses=l,ties=n-w-l,delta=(w-l)/n,boot025=quantile(.025),boot975=quantile(.975),p_exact=p)

def audit(job,partial=False):
    folder=Path('horizon')/job;first,arms=panels[job];rows=read(folder/'episodes.csv')
    weights=read(folder/'weights.csv')
    assert [r['arm'] for r in weights]==arms[1:]
    for r in weights:assert sha(Path(r['path']))==r['sha256']
    assert job=='prompt_eval';count=8
    expected={first+100*k+j:k for k in range(3) for j in range(count)}
    actual=sorted({int(r['seed']) for r in rows})
    assert (partial and actual==sorted(expected)[:len(actual)]) or actual==sorted(expected)
    assert len(rows)==len(arms)*len(actual) and len({r['layout'] for r in rows})==len(actual)
    trace=[];scores={};steps=0
    for s in actual:
        batch=[r for r in rows if int(r['seed'])==s];assert [r['arm'] for r in batch]==arms
        assert len({(r['initial'],r['layout']) for r in batch})==1
        noise=np.random.default_rng(100*s).random((520,7));scores[s]={}
        for r in batch:
            a=r['arm'];path=folder/'test'/f'{s}_{a}.npz';assert sha(path)==r['sha256'],path
            assert int(r['task'])==expected[s]
            with np.load(path,allow_pickle=False) as x:
                n=int(r['n']);steps+=n;y=int(r['ok']);ids=x['ids'];post=x['post']
                assert str(x['initial'])==r['initial'] and int(x['ok'])==y and y in (0,1)
                assert 1<=n<=520 and (y or n==520) and ids.shape==(n,7)
                assert ids.min()>=31744 and ids.max()<32000
                assert x['logits'].shape==(n,7,256) and np.isfinite(x['logits']).all()
                assert np.isfinite(x['actions']).all() and (abs(x['actions'][:,6])==1).all()
                assert all(len(x[k])==n for k in ('pre','post','states','imagesha','reward','stats','contact','actions'))
                np.testing.assert_array_equal(x['u'],noise[:n])
                g=post[:,-2:].sum(1);at=np.flatnonzero(g>=1)
                assert int(r['first'])==(int(at[0]+1) if len(at) else -1)
                assert int(r['goals'])==g[-1] and y==int(g[-1]==2)==int(x['reward'][-1]>0)
                assert not (x['reward'][:-1]>0).any() and not (g[:-1]==2).any()
                initial=(x['states'][0],x['imagesha'][0],x['pre'][0])
                assert hashlib.sha256(initial[2][3:9].tobytes()).hexdigest()==r['layout']
                if a=='base':ref=initial;base=ids
                for u,v in zip(initial,ref):np.testing.assert_array_equal(u,v)
                common=min(len(base),n);diff=np.flatnonzero((base[:common]!=ids[:common]).any(1))
                trace.append(dict(seed=s,task=expected[s],arm=a,first_change=int(diff[0]+1) if len(diff) else -1,common=common))
                scores[s][a]=y
    suffix='_partial' if partial else ''
    print(job,'verified',len(rows),'episodes',steps,'actions',len(actual),'layouts',flush=True)
    summary=[];pairs=[]
    for group,ks in [('all',[0,1,2]),('source',[0,1]),('transfer',[2]),('task0',[0]),('task1',[1])]:
        use=[[s for s in actual if expected[s]==k] for k in ks]
        if any(len(g)!=count for g in use):continue
        for a in arms:
            y=[scores[s][a] for g in use for s in g]
            sub=[r for r in rows if r['arm']==a and int(r['task']) in ks]
            summary.append(dict(group=group,arm=a,ok=sum(y),n=len(y),rate=sum(y)/len(y),first=sum(int(r['first'])>0 for r in sub),steps=sum(int(r['n']) for r in sub)))
            for b in arms:
                if a==b:continue
                diff=[[scores[s][a]-scores[s][b] for s in g] for g in use]
                pairs.append(dict(group=group,arm=a,reference=b,**compare(diff)))
    for name,table in [('summary',summary),('pairs',pairs),('divergence',trace)]:
        if table:save(folder/f'{name}{suffix}.csv',table)
    for r in summary:
        if r['group']=='all':print(r)

if __name__=='__main__':audit(sys.argv[1],'--partial' in sys.argv)
