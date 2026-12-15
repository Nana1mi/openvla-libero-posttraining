"""Independent fresh-layout reproduction. The archived adapter is evaluated unchanged."""
from online2_common import *
import random
root=Path('horizon/renew');ev=root/'eval'
train=['fresh'];names=['base','old','fresh']
ks=list(range(4));seed=15122027
def pool_plan():
    return [dict(task=str(k),seed=str(s),rep='0',noise=str(100*s)) for k in ks for s in range(171100+100*k,171116+100*k)]
def plan():
    return [dict(task='3',seed=str(s),arm=a,noise=str(100*s+93)) for a in names for s in range(172400,172424)]
def source():return read(root/'episodes.csv')
def slot(n,m):return [int((i+.5)*n/m) for i in range(m)]
def selected():
    g=source();assert len(g)==64
    d=[];screen=[]
    for k in ks:
        sub=[r for r in g if int(r['task'])==k];assert len(sub)==16
        c=[r for r in read(root.parent/'retry/selection.csv') if r['side']=='cal' and int(r['task'])==k]
        assert len(c)==3
        for b in c:
            d.append({a:b[a] for a in list(g[0])+['side','frames_used']})
        pos=[r for r in sub if r['ok']=='1'];copies=0
        random.Random(seed+k+20).shuffle(pos)
        for i,r in enumerate(pos):
            n=48//len(pos)+int(i<48%len(pos))
            copies+=max(0,n-int(r['frames']))
            d.append(dict(**r,side='fresh',frames_used=n))
        screen.append(dict(task=k,attempts=16,success=len(pos),steps=sum(int(r['n']) for r in sub),copies=copies))
    fixed(root/'screen.csv',screen)
    if min(r['success'] for r in screen)==0:return []
    return d
def samples(r):
    f=Path(r['file']);assert sha(f)==r['sha256'],f
    with np.load(f,allow_pickle=False) as z:
        ix=z['idx'];assert np.array_equal(ix,np.arange(0,int(r['n']),8))
        q=slot(len(ix),int(r['frames_used']))
        rgb=z['rgb'][q];y=z['ids'][ix[q]]
        assert np.array_equal(z['imagesha'][ix[q]],[hashlib.sha256(x.tobytes()).hexdigest() for x in rgb])
        return rgb,y

def prepare():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    for f in [root,root/'raw',ev,ev/'raw']:f.mkdir(exist_ok=True)
    used={r['seed'] for p in root.parent.rglob('episodes.csv') if root not in p.parents for r in read(p) if 'seed' in r}
    used.update(r['seed'] for r in read(root.parent/'option/plan.csv'))
    pool=pool_plan();hold=plan()
    assert len({r['seed'] for r in pool+hold})==88 and not used.intersection(r['seed'] for r in pool+hold)
    fixed(root/'plan.csv',pool);fixed(ev/'plan.csv',hold)
    r,=[r for r in read(root.parent/'retry/fits.csv') if r['arm']=='fresh']
    assert sha(root.parent/'retry/fresh.pt')==r['sha256']
    fixed(root/'parent.csv',[r])
    print('verified renew plans',len(pool),len(hold))
if __name__=='__main__':prepare()
