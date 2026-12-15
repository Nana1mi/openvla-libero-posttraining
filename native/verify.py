import numpy as np,csv,hashlib,json,sys
from pathlib import Path
from audit import auc,write
root=Path('native')
def check(z,temp):
    logits=z['logits'].astype(float);logits[0]/=temp;logits-=logits.max(axis=-1,keepdims=True)
    lp=logits-np.log(np.exp(logits).sum(axis=-1,keepdims=True));ids=z['ids'];n=len(ids)
    st=z['stats'];H=-(np.exp(lp)*lp).sum(axis=-1);err=float(np.max(abs(H-st[:,:,1])))
    # Bound every raw logit by the midpoints to adjacent representable FP16 values.
    raw=z['logits'];left=(raw.astype(float)-np.nextafter(raw,np.float16(-np.inf)))*.5
    right=(np.nextafter(raw,np.float16(np.inf))-raw.astype(float))*.5
    left[0]/=temp;right[0]/=temp
    lmin=lp-left-np.log(np.exp(lp+right).sum(-1,keepdims=True))
    lmax=np.minimum(0,lp+right-np.log(np.exp(lp-left).sum(-1,keepdims=True)))
    low=-lmin*np.exp(lmin);high=-lmax*np.exp(lmax)
    hmin=np.minimum(low,high).sum(-1);hmax=np.where((lmin<=-1)&(lmax>=-1),1/np.e,np.maximum(low,high)).sum(-1)
    assert (st[:,:,1]>=hmin-1e-5).all() and (st[:,:,1]<=hmax+1e-5).all()
    pick=lambda x:np.take_along_axis(x,(ids-31744)[...,None],axis=-1)[:,:,0]
    assert (st[:,:,3]>=pick(lmin)-1e-5).all() and (st[:,:,3]<=pick(lmax)+1e-5).all()
    cmin=np.exp(lmin).cumsum(-1);cmax=np.exp(lmax).cumsum(-1)
    assert (pick(cmin-np.exp(lmin))<=z['u']+1e-5).all() and (pick(cmax)>=z['u']-1e-5).all()
    ok=z['post'][:,-2:].all(axis=-1);assert not ok[:-1].any() and np.array_equal(ok,z['reward']>0)
    p=np.exp(lp[:,6,:65]).sum(-1).clip(1e-15,1-1e-15)
    hb=-p*np.log(p)-(1-p)*np.log1p(-p)
    return dict(n=n,ok=int(ok[-1]),max_H_error=err,mean_abs_H_error=abs(H-st[:,:,1]).mean(),H=st[:,:,1].mean(),H150=st[:150,:,1].mean(),binary=hb.mean(),binary150=hb[:150].mean())
def forks():
    demo=np.load('demo0.npz');data=[];pairs={}
    for row in csv.DictReader((root/'fork.csv').open()):
        t=int(row['t']);rep=int(row['rep']);T=float(row['temp']);i=3*rep+[.7,1.,1.3].index(T);f=root/'forks'/f'{t}_{i}.npz'
        with np.load(f) as z:
            r=check(z,T);assert r['ok']==int(row['ok']);assert r['n']==int(row['steps']);np.testing.assert_allclose(z['states'][0],demo['states'][t],atol=1e-8)
            u=np.random.default_rng(880000+10*t+rep).random((360,7));np.testing.assert_array_equal(u[:r['n']],z['u'])
            err=np.mean(abs(z['actions'][0,:6]-demo['actions'][t,:6]));assert abs(err-float(row['err6']))<1e-6
            row['command']=z['actions'][0];pairs.setdefault((t,rep),{})[T]=row
            data.append(dict(t=t,rep=rep,temp=T,**r,sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
    write('fork_audit.csv',data);print('audited forks',len(data),sum(r['n'] for r in data))
    paired=[]
    for (t,rep),p in pairs.items():
        for T in [.7,1.3]:
            delta=abs(p[T]['command']-p[1.]['command'])
            paired.append(dict(t=t,rep=rep,temp=T,changed=int(delta.any()),motion=int(delta[:6].any()),grip=int(delta[6]>0),dH=float(p[T]['H'])-float(p[1.]['H']),dMAE=float(p[T]['err6'])-float(p[1.]['err6']),dOK=int(p[T]['ok'])-int(p[1.]['ok'])))
    write('paired.csv',paired)
    for T in [.7,1.,1.3]:
        print(T,{k:round(float(np.mean([float(p[T][k]) for p in pairs.values()])),6) for k in ['H','err6','err3','grip','next_xyz','ok','steps']})
        print('win/loss vs 1',*[sum(int(p[T]['ok'])-int(p[1.]['ok'])==k for p in pairs.values()) for k in [1,-1]])
def test():
    res=[];starts={};old={r['initial'] for r in csv.DictReader((root/'base_episodes.csv').open())}
    for row in csv.DictReader((root/'test.csv').open()):
        arm=row['arm'];s=int(row['seed']);f=root/'test'/f'{arm}_{s}.npz'
        assert hashlib.sha256(f.read_bytes()).hexdigest()==row['sha256']
        with np.load(f) as z:
            r=check(z,1);assert int(row['ok'])==r['ok'] and r['n']==int(row['n'])
            h=hashlib.sha256(z['states'][0].tobytes()+z['rgb'][0].tobytes()).hexdigest();assert h==starts.setdefault(s,h)==row['initial'] and h not in old
            np.testing.assert_array_equal(z['u'],np.random.default_rng(s*100).random((520,7))[:r['n']]);res.append(dict(arm=arm,seed=s,**r))
    assert len(starts)==len(set(starts.values()));write('test_audit.csv',res);print('verified test',len(res),sum(r['n'] for r in res))
    for arm in ['base','grpo','route','em']:
        rows=[r for r in res if r['arm']==arm];print(arm,[r['ok'] for r in rows],np.mean([r['H'] for r in rows]),np.mean([r['H150'] for r in rows]))
        if arm=='base':
            for k in ['H','H150','binary','binary150']:
                f,s=[[r[k] for r in rows if r['ok']==v] for v in [0,1]]
                if f and s:print(k,'AUROC',auc(f,s))
if __name__=='__main__':
    if 'fork' in sys.argv:forks()
    if 'test' in sys.argv:test()
