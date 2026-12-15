import numpy as np,csv,sys,math,hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
raw=root/'raw'
def write(name,rows):
    with (root/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def read(name):
    with (root/name).open() as f:return list(csv.DictReader(f))
def auc(y,x):
    y=np.asarray(y,bool);x=np.asarray(x);d=x[y,None]-x[~y]
    return float(((d>0)+.5*(d==0)).mean()) if d.size else np.nan
def avg(a):return np.mean(a) if len(a) else np.nan
def prob(z):
    z=z.astype(float);z-=z.max(-1,keepdims=True);lp=z-np.log(np.exp(z).sum(-1,keepdims=True));return np.exp(lp),lp
def verify(x):
    ids=x['ids']-31744;assert ids.min()>=0 and ids.max()<256
    p,lp=prob(x['logits']);assert abs(p.sum(-1)-1).max()<1e-10
    pick=lambda a:np.take_along_axis(a,ids[...,None],-1)[...,0]
    u=x['u'].astype('f');right=pick(p.cumsum(-1));left=right-pick(p)
    miss=np.maximum(u-right,left-u);assert miss.max()<1e-6,miss.max()
    np.testing.assert_array_equal(x['actions'][:,6],np.where(ids[:,6]<65,-1,1))
    goals=x['post'][:,-2:].all(1);np.testing.assert_array_equal(goals,x['reward']>0);assert not goals[:-1].any()
    if 'stats' in x:
        np.testing.assert_allclose(pick(lp),x['stats'][:,:,3],atol=2e-6)
        np.testing.assert_allclose(-(p*lp).sum(-1),x['stats'][:,:,1],atol=2e-6)
    return p,lp,int((miss>0).sum())

def baseline():
    data=[];summary=[];steps=[];features=[];files=sorted(raw.glob('b*.npz'))
    for file in files:
        seed=int(file.stem[1:]);x=dict(np.load(file));p,lp,miss=verify(x);k=int(x['task']);ok=int(x['success']);assert ok==x['reward'][-1]
        f=x['pre'];c=x['contact'].any(1);goal=f[:,-2:].sum(1);obj=f[:,3:9].reshape(-1,2,3);lift=obj[:,:,2]-obj[0,:,2]
        rising=((lift>.03)&(f[:,-2:]==0)).any(1);distance=np.linalg.norm(f[:,None,:3]-obj,axis=2);dist=(distance+f[:,-2:]).min(1)
        state=np.where(rising,'lifted',np.where(c,'contact',np.where(dist<.09,'near','far')))
        h=-(p*lp).sum(-1);op=p[:,6,:65].sum(-1).clip(1e-15,1-1e-15);binary=-op*np.log(op)-(1-op)*np.log1p(-op)
        metrics=dict(all=h.mean(1),xyz=h[:,:3].mean(1),rot=h[:,3:6].mean(1),grip=h[:,6],binary=binary)
        n=len(h);assert n>=150;idx=np.arange(n)
        for j in idx:steps.append(dict(task=k,seed=seed,step=j+1,ok=ok,goals=int(goal[j]),contact=int(c[j]),phase=state[j],distance=dist[j],open_p=op[j],**{key:v[j] for key,v in metrics.items()}))
        blocks=dict(full=idx>=0,early=idx<150,late_early=(idx>=100)&(idx<150))
        for phase in ['far','near','contact','lifted']:
            for progress in (0,1):blocks[f'{phase}_{progress}']=(state==phase)&(goal==progress)
        for block,mask in blocks.items():
            if mask.any():data.append(dict(task=k,seed=seed,ok=ok,window=block,n=int(mask.sum()),**{key:v[mask].mean() for key,v in metrics.items()},legal=x['stats'][mask,:,2].mean(),rounding=miss))
        features.append([k,seed,1-ok,*np.eye(3)[k],*obj[0,:,:2].flatten(),c[:150].mean(),rising[:150].mean(),goal[:150].mean(),dist[149],dist[:150].mean(),binary[:150].mean()])
    write('entropy_episodes.csv',data);write('entropy_steps.csv',steps)
    for k in [0,1,2,'pool']:
        for window in blocks:
            d=[r for r in data if (r['task']==k or k=='pool') and r['window']==window];y=np.array([1-r['ok'] for r in d],int)
            if not len(d):continue
            for key in metrics:
                a=np.array([r[key] for r in d]);summary.append(dict(task=k,window=window,metric=key,ns=int(sum(y==0)),nf=int(sum(y)),success=avg(a[y==0]),failure=avg(a[y==1]),auc=auc(y,a)))
    write('entropy.csv',summary);print('episodes',len(files),'steps',len(steps),'sampling boundary cases',sum(r['rounding'] for r in data if r['window']=='full'))
    for r in summary:
        if r['metric']=='binary' and r['window'] in ['full','early']:print(r)
    if len(features)==36:increment(np.array(features))

def increment(f):
    # Leave one layout per task out of each fold. Fixed L2 penalty, standardized on training only.
    y=f[:,2];pred=[];rows=[]
    for width in [f.shape[1]-1,f.shape[1]]:
        X=f[:,3:width];p=np.zeros(len(y))
        for fold in range(12):
            test=(f[:,1]%100)==fold;train=~test;sd=X[train].std(0);sd[sd<1e-7]=1
            x=np.column_stack([np.ones(len(y)),(X-X[train].mean(0))/sd]);xtr=x[train];w=np.zeros(x.shape[1]);ridge=np.diag([0]+[4]*(len(w)-1))
            for _ in range(30):
                q=1/(1+np.exp(-xtr@w));g=xtr.T@(q-y[train])+ridge@w;H=(xtr.T*(q*(1-q)))@xtr+ridge;w-=np.linalg.solve(H,g)
            p[test]=1/(1+np.exp(-x[test]@w))
        pred.append(p);print('crossfit',width,'AUROC',auc(y,p),'Brier',np.mean((y-p)**2))
    for i in range(len(y)):rows.append(dict(task=int(f[i,0]),seed=int(f[i,1]),fail=int(y[i]),physical=pred[0][i],physical_binary=pred[1][i],binary=f[i,-1]))
    write('crossfit.csv',rows)

if __name__=='__main__' and 'baseline' in sys.argv:baseline()

def signp(w,l):return sum(math.comb(w+l,i) for i in range(w,w+l+1))/2**(w+l)
def branch():
    rows=read('paired.csv');seeds=sorted({int(r['seed']) for r in rows});names=list(dict.fromkeys(r['arm'] for r in rows));assert len(names)==7
    audits=[];local=[];total=0
    for seed in seeds:
        group=[r for r in rows if int(r['seed'])==seed];assert [r['arm'] for r in group]==names and len({r['sig'] for r in group})==1
        with np.load(raw/f'b{seed}.npz') as x:initial=x['states'][int(group[0]['t'])]
        crn=np.random.default_rng(seed+800000).random((180,7));cand=np.load(raw/f'c{seed}.npz')
        np.testing.assert_array_equal(cand['u'],np.random.default_rng(seed+400000).random((12,4,7)));assert str(cand['sig'])==group[0]['sig']
        tab=np.load(raw/f'p{seed}.npz');p,lp=prob(tab['z']);kl=(p*(lp-lp[:1])).sum(-1)
        np.testing.assert_allclose(kl,tab['kl'],atol=2e-6,rtol=2e-6)
        for i,r in enumerate(group):
            path=raw/f"f{seed}_{r['arm']}.npz";x=dict(np.load(path));n=len(x['ids']);total+=n;_,_,edge=verify(x)
            np.testing.assert_array_equal(crn[:n],x['u']);np.testing.assert_allclose(initial,x['states'][0],atol=1e-8,rtol=0)
            if not i:np.testing.assert_array_equal(tab['prefix'],x['ids'][0]);base=x
            assert int(r['ok'])==x['reward'][-1] and int(r['steps'])==n
            np.testing.assert_allclose(kl[i].mean(),float(r['kl']),atol=2e-6,rtol=2e-6)
            different=(x['ids'][:12]!=base['ids'][:12]).any(1)
            audits.append(dict(seed=seed,arm=r['arm'],miss=edge,n=n,ok=r['ok'],first_change=int(different.argmax()) if different.any() else -1,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        a=read(f'loc{seed}.csv');x=np.array([float(r['contrast']) for r in a]);y=np.array([float(r['score']) for r in a]);d=x[:,None]-x;g=y[:,None]-y;valid=(abs(d)>1e-5)&(abs(g)>1e-6)
        local.append(dict(seed=seed,count=int(valid.sum()//2),agreement=avg((d[valid]*g[valid]>0).astype(float)),top_gain=y[x.argmax()]-y[0],best_possible=y.max()-y[0],score_range=np.ptp(y),**{r['action']+'_score':r['score'] for r in a},**{r['action']+'_contrast':r['contrast'] for r in a}))
    write('audit.csv',audits);write('localization.csv',local);print('verified',len(audits),'steps',total,'rounding',sum(r['miss'] for r in audits),'first unchanged',sum(r['first_change']!=0 for r in audits))
    result=[];gate=[]
    for split in ['pilot','validation','all']:
        rr=[r for r in rows if r['split']==split or split=='all']
        if not rr:continue
        def arr(name,key):return np.array([float(r[key]) for r in rr if r['arm']==name])
        for name in names:
            ok=arr(name,'ok');dif=ok-arr('base','ok');wins=int(sum(dif>0));loss=int(sum(dif<0));sgn=-1 if name in ('wrong','careless') else 1
            row=dict(split=split,arm=name,n=len(ok),ok=int(ok.sum()),wins=wins,losses=loss,**{k:arr(name,k).mean() for k in ['lift40','contact40','lost40','wrong40','dist12','kl','base_nll','dx','dr','dg','length']});result.append(row)
            if split=='validation' and name not in ['base','neutral']:
                pilot=[r for r in result if r['split']=='pilot'];pilotdif=next(x['ok'] for x in pilot if x['arm']==name)-pilot[0]['ok']
                gate.append(dict(arm=name,direction=sgn,p=signp(wins,loss) if sgn>0 else signp(loss,wins),pilot=bool(pilotdif*sgn>=0),physical=bool(sgn*(arr(name,'lift40')-arr('base','lift40')).mean()>=0),neutral=bool(name=='feedback' or sgn*(ok-arr('neutral','ok')).sum()>0)))
    prev=0
    for j,row in enumerate(sorted(gate,key=lambda r:r['p'])):
        prev=max(prev,min(1,row['p']*(len(gate)-j)));row.update(holm=prev,passed=prev<=.05 and row['pilot'] and row['physical'] and row['neutral'])
    write('summary.csv',result)
    if gate:write('gate.csv',gate)
    if (root/'aligned.csv').exists():
        al=read('aligned.csv');write('expert.csv',[dict(arm=name,**{k:np.mean([float(r[k]) for r in al if r['arm']==name]) for k in ['nll','nll_xyz','nll_rot','nll_grip','kl','mae_xyz','mae_rot','grip_err']}) for name in names])
    write('manifest.csv',[dict(file=p.name,size=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(raw.glob('*.npz'))])

if __name__=='__main__' and 'branch' in sys.argv:branch()
