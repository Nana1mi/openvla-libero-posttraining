"""Retrospective two-stage data acquisition. Each arm reads only its assigned rewards."""
from online2_common import *
import random
root=Path('horizon/retry');ev=root/'eval'
train=['fresh','retry','shuffle','repeat'];names=['base']+train
ks=list(range(4));seed=15122027
def source():
    return [r for name in ['expand','breadth','retest_pool'] for r in read(root.parent/name/'episodes.csv')]
def slot(n,m):return [int((i+.5)*n/m) for i in range(m)]
def selected():
    rows=source()
    assert len(rows)==320 and len({r['seed'] for r in rows})==80
    ix={(r['seed'],int(r['rep'])):r for r in rows}
    assert len(ix)==320 and len({r['initial'] for r in rows})==80
    data=[];log=[];screen=[]
    for k in ks:
        seeds=sorted({r['seed'] for r in rows if int(r['task'])==k});assert len(seeds)==20
        random.Random(seed+k).shuffle(seeds)
        pilots=[ix[s,0] for s in seeds[:8]]
        fail=[int(r['ok']=='0') for r in pilots];perm=fail.copy();random.Random(seed+k+10).shuffle(perm)
        for s in seeds[16:19]:data.append(dict(**ix[s,0],side='cal',frames_used=4))
        for name,mask in zip(train,[[0]*8,fail,perm,[1]*8]):
            second=[ix[seeds[i if m else i+8],m] for i,m in enumerate(mask)]
            batch=pilots+second
            for i,r in enumerate(batch):log.append(dict(**r,arm=name,index=i))
            pos=[r for r in batch if r['ok']=='1']
            assert pos
            random.Random(seed+k+20).shuffle(pos)
            copies=0
            for i,r in enumerate(pos):
                n=48//len(pos)+int(i<48%len(pos))
                data.append(dict(**r,side=name,frames_used=n))
                copies+=max(0,n-int(r['frames']))
            screen.append(dict(task=k,arm=name,attempts=len(batch),steps=sum(int(r['n']) for r in batch),layouts=len({r['seed'] for r in batch}),
                success=len(pos),covered=len({r['seed'] for r in pos}),retries=sum(mask),rescued=sum(m*f*int(r['ok']) for m,f,r in zip(mask,fail,second)),
                repeated=sum(m*(1-f)*int(r['ok']) for m,f,r in zip(mask,fail,second)),copies=copies))
    fixed(root/'allocation.csv',log);fixed(root/'screen.csv',screen)
    return data
def samples(r):
    f=Path(r['file']);assert sha(f)==r['sha256'],f
    with np.load(f,allow_pickle=False) as z:
        ix=z['idx'];assert np.array_equal(ix,np.arange(0,int(r['n']),8))
        q=slot(len(ix),int(r['frames_used']))
        rgb=z['rgb'][q];y=z['ids'][ix[q]]
        assert np.array_equal(z['imagesha'][ix[q]],[hashlib.sha256(x.tobytes()).hexdigest() for x in rgb])
        return rgb,y
def plan():
    return [dict(task=str(k),seed=str(s),arm=a,noise=str(100*s+93)) for k in ks for a in names for s in range(151100+100*k,151112+100*k)]
def prepare():
    root.mkdir(exist_ok=True);ev.mkdir(exist_ok=True);(ev/'raw').mkdir(exist_ok=True)
    rows=source()
    for r in rows:
        f=Path(r['file']);assert sha(f)==r['sha256']
        with np.load(f,allow_pickle=False) as z:
            assert str(z['initial'])==r['initial'] and str(z['seed'])==r['seed'] and str(z['rep'])==r['rep']
            assert int(r['ok'])==int(z['post'][-1].all())==int(z['reward'][-1]>0)
            assert int(r['n'])==len(z['post']) and int(r['frames'])==len(z['idx'])
            commands(z['ids'],z['actions'])
    d=selected()
    for r in d:samples(r)
    fixed(root/'selection.csv',d);fixed(ev/'plan.csv',plan())
    old={r['seed'] for p in root.parent.rglob('episodes.csv') if root not in p.parents for r in read(p) if 'seed' in r}
    assert not old.intersection(r['seed'] for r in plan())
    print('verified retry inputs',len(rows),len(d),len(plan()),flush=True)
if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    prepare()
