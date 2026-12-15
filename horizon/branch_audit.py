"""Independent audit of paired joint-action and token mixture rollouts."""
import sys,hashlib
from pathlib import Path
import numpy as np
import decode_audit
from verify import read,save,sha,compare

arms=['base','sft','grpo','first','second','token','packet','hard_prefix']
root=Path('horizon/branch')
spec={2:list(range(98100,98106)),3:list(range(98200,98206))}

def order(post):
    assert post.ndim==2 and post.shape[1]==2 and np.isin(post,[0,1]).all()
    reached=np.flatnonzero(post.any(1))
    if not len(reached):return -1,'neither'
    i=int(reached[0]);a,b=post[i]
    return i+1,('both' if a and b else 'first' if a else 'second')

def record(r,x,u):
    n=int(r['n']);y=int(r['ok']);ids=x['ids'];post=x['post'][:,-2:]
    assert 0<n<=520 and (y or n==520) and int(x['ok'])==y and str(x['initial'])==r['initial']
    assert ids.shape==(n,7) and ids.min()>=31744 and ids.max()<32000
    assert x['logits'].shape==(n,7,256) and np.isfinite(x['logits']).all()
    assert x['contact'].shape==(n,2) and np.isin(x['contact'],[0,1]).all()
    assert x['post'].shape==x['pre'].shape==(n,11) and np.isfinite(x['post']).all()
    assert x['reward'].shape==(n,) and np.isfinite(x['reward']).all()
    assert len(x['imagesha'])==len(x['states'])==len(x['stats'])==n
    assert not x['pre'][0,-2:].all()
    assert hashlib.sha256(x['pre'][0,3:9].tobytes()).hexdigest()==r['layout']
    np.testing.assert_array_equal(x['u'],u[:n])
    assert not post[:-1].all(1).any() and not (x['reward'][:-1]>0).any()
    assert int(post[-1].all())==y==int(x['reward'][-1]>0) and int(post[-1].sum())==int(r['goals'])
    t,which=order(post);assert t==int(r['first'])
    return dict(task=r['task'],seed=r['seed'],arm=r['arm'],ok=y,n=n,time=t,order=which,
                initial_goals=int(x['pre'][0,-2:].sum()),lost=int((post[1:]<post[:-1]).any()))

def audit(partial=False):
    rows=read(root/'episodes.csv');weights=read(root/'weights.csv')
    assert [r['arm'] for r in weights]==arms[1:]
    for r in weights:assert sha(Path(r['path']))==r['sha256']
    train=read(Path('horizon/expand/episodes.csv'));assert len(train)==64
    for key in ('seed','initial'):assert not {r[key] for r in train}&{r[key] for r in rows}
    expected={s:k for k,seeds in spec.items() for s in seeds}
    actual=sorted({int(r['seed']) for r in rows});assert actual and len(actual)%3==0
    assert actual==sorted(expected)[:len(actual)] and (partial or len(actual)==12)
    assert len({r['layout'] for r in rows})==len({r['initial'] for r in rows})==len(actual)
    details=[];scores={}
    for s in actual:
        batch=[r for r in rows if int(r['seed'])==s];assert [r['arm'] for r in batch]==arms
        assert len({(r['initial'],r['layout']) for r in batch})==1
        u=np.random.default_rng(100*s).random((520,7));scores[s]={}
        for r in batch:
            a=r['arm'];p=root/'test'/f'{s}_{a}.npz';assert sha(p)==r['sha256'] and int(r['task'])==expected[s]
            with np.load(p,allow_pickle=False) as x:
                event=record(r,x,u);details.append(event);scores[s][a]=event['ok']
                first=tuple(x[key][0] for key in ('states','imagesha','pre','contact'))
                if a=='base':initial=first
                for ref,cur in zip(initial,first):np.testing.assert_array_equal(ref,cur)
    decode_audit.panels['branch']=(98100,arms);decode_audit.main('branch')
    suffix='_partial' if partial else '';save(root/f'order{suffix}.csv',details)
    summary=[];pairs=[]
    for group,ks in [('all',[2,3]),('scene5',[2]),('scene6',[3])]:
        if not all(s in scores for k in ks for s in spec[k]):continue
        for a in arms:
            sub=[r for r in details if int(r['task']) in ks and r['arm']==a]
            summary.append(dict(group=group,arm=a,n=len(sub),ok=sum(r['ok'] for r in sub),lost=sum(r['lost'] for r in sub),
                                **{o:sum(r['order']==o for r in sub) for o in ('first','second','both','neither')}))
            if a=='packet':
                for b in arms:
                    if b==a:continue
                    groups=[[scores[s][a]-scores[s][b] for s in spec[k]] for k in ks]
                    pairs.append(dict(group=group,arm=a,reference=b,**compare(groups)))
    if summary:
        save(root/f'summary{suffix}.csv',summary);save(root/f'pairs{suffix}.csv',pairs)
    for r in pairs:
        if r['reference']=='token':print('primary',r)
    print('branch verified',len(rows),'episodes',sum(r['n'] for r in details),'actions')

if __name__=='__main__':audit('--partial' in sys.argv)
