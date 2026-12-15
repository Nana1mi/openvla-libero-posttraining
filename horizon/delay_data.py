"""Matched successful rollouts, with no evaluation feedback for data selection."""
from online2_common import *
import random
root=Path('horizon/delay');ev=root/'eval'
train=['early','late','random','both'];names=['base']+train
ks=[0,1,3];seed=15122026
def source():
    return [r for name in ['expand','breadth','retest_pool'] for r in read(root.parent/name/'episodes.csv')]
def slot(n,m):return [int((i+.5)*n/m) for i in range(m)]
def selected():
    rows=source()
    assert len(rows)==320 and len({r['seed'] for r in rows})==80
    groups={};pairs=[];left=[];data=[]
    for r in rows:groups.setdefault(int(r['seed']),[]).append(r)
    for s,g in sorted(groups.items()):
        assert len(g)==4 and [int(r['rep']) for r in g]==list(range(4)) and len({r['initial'] for r in g})==1
        a=[r for r in g if r['ok']=='1' and 0<int(r['first'])<=192]
        b=[r for r in g if r['ok']=='1' and int(r['first'])>192]
        if a and b:pairs.append((a[0],b[0]))
        else:left.append(g[0])
    assert len(pairs)==16 and [sum(r['task']==str(k) for r,t in pairs) for k in ks]==[7,3,6]
    rnd=random.Random(seed);late=set(rnd.sample(range(16),8));odd=set(rnd.sample(range(16),8))
    for i,pair in enumerate(pairs):
        for j,r in enumerate(pair):
            data.append(dict(**r,side=train[j],pair=i,rand=int(j==int(i in late)),parity=int(i in odd)^j))
    for k in ks:
        for r in [r for r in left if int(r['task'])==k][:4]:data.append(dict(**r,side='cal',pair=-1,rand=-1,parity=-1))
    assert len(data)==44 and len({r['seed'] for r in data})==28
    return data
def samples(r):
    f=Path(r['file']);assert sha(f)==r['sha256'],f
    with np.load(f,allow_pickle=False) as z:
        ix=z['idx'];assert np.array_equal(ix,np.arange(0,int(r['n']),8))
        q=slot(len(ix),4 if r['side']=='cal' else 12)
        rgb=z['rgb'][q];y=z['ids'][ix[q]]
        assert len(set(q))==len(q) and np.array_equal(z['imagesha'][ix[q]],[hashlib.sha256(x.tobytes()).hexdigest() for x in rgb])
        return rgb,y
def plan():
    return [dict(task=str(k),seed=str(s),arm=a,noise=str(100*s+93)) for k in ks for a in names for s in range(141100+100*k,141112+100*k)]
def prepare():
    root.mkdir(exist_ok=True);ev.mkdir(exist_ok=True);(ev/'raw').mkdir(exist_ok=True)
    rows=source();metrics=[]
    for k in range(4):
        g=[r for r in rows if r['task']==str(k)]
        for r in g:
            f=Path(r['file']);assert sha(f)==r['sha256']
            with np.load(f,allow_pickle=False) as z:
                p=z['post'];n=len(p)
                assert n==int(r['n']) and n>192 and int(r['ok'])==int(p[-1].all())==int(z['reward'][-1]>0)
                assert not p[:-1].all(1).any() and int(r['first'])==progress(k,p)['first']
                assert str(z['initial'])==r['initial'] and str(z['seed'])==r['seed'] and str(z['rep'])==r['rep']
                commands(z['ids'],z['actions'])
        for m in ['all','progress192']:
            v=[r for r in g if m=='all' or 0<int(r['first'])<=192]
            cost=sum(int(r['n']) for r in v)+(len(g)-len(v))*192
            wins=[r for r in v if r['ok']=='1']
            metrics.append(dict(task=k,method=m,completed=len(v),steps=cost,success=len(wins),covered=len({r['seed'] for r in wins}),per10k=10000*len(wins)/cost))
    d=selected()
    for r in d:samples(r)
    fixed(root/'selection.csv',d);fixed(root/'screen.csv',metrics);fixed(ev/'plan.csv',plan())
    old={r['seed'] for p in root.parent.rglob('episodes.csv') if root not in p.parents for r in read(p) if 'seed' in r}
    assert not old.intersection(r['seed'] for r in plan())
    print('verified delay inputs',len(rows),len(d),len(plan()),flush=True)
if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    prepare()
