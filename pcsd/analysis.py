from pathlib import Path
import csv, hashlib, itertools, math
import numpy as np

base=Path('pcsd')
def read(path):
    with path.open() as f:return list(csv.DictReader(f))
def save(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def audit(root,span):
    samples=[];counts=[];manifest=[]
    for f in sorted((root/'raw').glob('t*.npz')):
        with np.load(f) as x:
            seed=int(x['seed']);task=int(x['task']);phase=int(x['phase']);a=[];y=[];steps=0;noise=[];states=[]
            for j in range(6):
                with np.load(root/'raw'/f'r{seed}_{j}.npz') as r:
                    m=x['rep']==j;ii=r['idx'];steps+=len(r['ids']);y.append(int(r['ok']));a.append(r['ids'][:span]);states.append(r['states'][0]);noise.append(r['u'])
                    assert y[-1]==int(r['reward'][-1]>0) and np.all(x['y'][m]==y[-1])
                    np.testing.assert_array_equal(x['ids'][m],r['ids'][ii]);np.testing.assert_array_equal(x['z'][m],r['logits'][ii]);np.testing.assert_array_equal(x['h'][m],r['hidden'])
                    np.testing.assert_array_equal(states[0],states[-1])
                    if j%2:np.testing.assert_array_equal(a[-1],a[-2])
                    n=min(len(noise[j%2]),len(noise[j]));np.testing.assert_array_equal(noise[j%2][span:n],noise[j][span:n])
            q=np.reshape(y,(3,2)).mean(1);distinct=len(np.unique(a,axis=0))
            counts.append(dict(task=task,phase=phase,seed=seed,distinct=distinct,steps=steps,success=sum(y),mixed=int(min(y)<max(y)),informative=int(q.min()!=q.max())))
    save(root/'audit.csv',counts);print(root,'audit', {k:sum(r[k] for r in counts) for k in list(counts[0])[3:]})
    for f in sorted([*(root/'raw').glob('*.npz'),*(root/'ck').glob('*.pt'),*(root/'test').glob('*.npz')]):
        manifest.append(dict(file=f.as_posix(),bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
    save(root/'manifest.csv',manifest)
    for row in read(root/'values.csv'):
        d={k:float(v) for k,v in row.items()}
        if not any(r['seed']==d['seed'] and r['action_group']==d['action_group'] for r in samples):samples.append(d)
    return samples

def fit(x,y,xt,penalty=4.):
    mu=x.mean(0);sd=x.std(0);sd[sd<1e-6]=1
    def norm(x):return np.column_stack([np.ones(len(x)),np.clip((x-mu)/sd,-3,3)])
    x=norm(x);xt=norm(xt);w=np.zeros(x.shape[1]);reg=np.eye(len(w))*penalty;reg[0,0]=.01
    sigmoid=lambda z:1/(1+np.exp(-z))
    for _ in range(30):
        p=sigmoid(x@w);g=x.T@(p-y)+reg@w;h=x.T@((p*(1-p))[:,None]*x)+reg
        w-=np.linalg.solve(h,g)
    return sigmoid(xt@w),w

def predict(root,records):
    data=[]
    for r in records:
        for j in (0,1):
            ys=np.array([a[f'y{j}'] for a in records if a['seed']==r['seed']]);a=(r[f'y{j}']-ys.mean())/(ys.std()+1e-8)
            data.append(dict(**r,fold=j,env=a,outcome=r[f'y{1-j}']))
    basic=['task','phase','distance','lift','contact','base','env']
    models={'prior':[], 'pos':['pos'],'neg':['neg'],'student':['base'],'contrast':['contrast'],'env':['env'],'physics':['task','phase','contact','distance','lift'],'basic':basic,'plus':basic+['contrast'],'dims':basic+['xyz','rot','grip']}
    pre=['task','phase','contact','base','env']
    models.update(pre_only=pre,pre_plus=pre+['contrast'])
    y=np.array([r['outcome'] for r in data]);seeds=np.array([int(r['seed']) for r in data]);folds=[];rows=[]
    for name,features in models.items():
        x=np.array([[r[f] for f in features] for r in data],dtype=float)
        for s in np.unique(seeds):
            m=seeds==s;p,w=fit(x[~m],y[~m],x[m]);t=y[m];r=data[np.flatnonzero(m)[0]]
            folds.append(dict(seed=s,task=int(r['task']),phase=int(r['phase']),model=name,brier=np.mean((t-p)**2),logloss=-np.mean(t*np.log(p)+(1-t)*np.log1p(-p)),coef_D=w[-1] if 'contrast' in features else ''))
        subset=[r for r in folds if r['model']==name];rows.append(dict(model=name,**{k:np.mean([r[k] for r in subset]) for k in ('brier','logloss')}))
    save(root/'folds.csv',folds);save(root/'predict.csv',rows);print(root,rows[-5:])
    checks=[]
    for s in np.unique(seeds):
        for k in ('basic','plus'):
            vals=[];features=models[k];x=np.array([[r[f] for f in features] for r in data])
            for u in np.unique(seeds[seeds!=s]):
                m=(seeds!=s)&(seeds!=u);p,_=fit(x[m],y[m],x[seeds==u]);vals.append(np.mean((p-y[seeds==u])**2))
            if k=='basic':b=np.mean(vals)
            else:checks.append(dict(removed=s,basic=b,plus=np.mean(vals),delta=np.mean(vals)-b))
    save(root/'sensitivity.csv',checks)

def test(root):
    records=read(root/'test.csv');seeds=sorted({int(r['seed']) for r in records});assert len(seeds)==8 and len(records)==80
    scores={};div=[];summary=[];pairs=[];bytask=[]
    for s in seeds:
        rows=[r for r in records if int(r['seed'])==s];assert len({r['initial'] for r in rows})==1 and len({r['arm'] for r in rows})==10
        traces={}
        for r in rows:
            a=r['arm'];f=root/'test'/f'{s}_{a}.npz';assert hashlib.sha256(f.read_bytes()).hexdigest()==r['sha256']
            with np.load(f) as t:
                assert int(t['ok'])==int(r['ok'])==int(t['reward'][-1]>0)==int(t['post'][-1,-2:].sum()==2)
                assert len(t['reward'])==int(r['n']) and (t['ok'] or len(t['reward'])==520)
                np.testing.assert_array_equal(t['u'],np.random.default_rng(s*100).random((len(t['reward']),7)))
                traces[a]=t['ids'];scores.setdefault(a,[]).append(int(r['ok']))
        for a in traces:
            n=min(len(traces[a]),len(traces['road']));hit=np.flatnonzero((traces[a][:n]!=traces['road'][:n]).any(1))
            div.append(dict(seed=s,arm=a,first_vs_road=int(hit[0]+1) if len(hit) else -1,common_horizon=n))
    for a,y in scores.items():
        rows=[r for r in records if r['arm']==a];summary.append(dict(arm=a,ok=sum(y),n=len(y),success=np.mean(y),task0=sum(y[:4]),task1=sum(y[4:]),first_reached=sum(int(r['first'])>0 for r in rows),steps=sum(int(r['n']) for r in rows)))
        for b,z in scores.items():
            if a==b:continue
            diff=np.subtract(y,z);w=int((diff>0).sum());l=int((diff<0).sum());n=w+l
            p=min(1.,2*sum(math.comb(n,j) for j in range(min(w,l)+1))/2**n)
            support=np.array(list(itertools.product(range(4),repeat=4)))
            boot=(diff[:4][support].sum(1)[:,None]+diff[4:][support].sum(1)[None,:])/8
            pairs.append(dict(arm=a,ref=b,wins=w,losses=l,ties=8-n,delta=diff.mean(),boot025=np.quantile(boot,.025),boot975=np.quantile(boot,.975),p_exact=p))
    save(root/'summary.csv',summary);save(root/'pairs.csv',pairs);save(root/'divergence.csv',div);print(summary)

if __name__=='__main__':
    for root,span in [(base,1),(base/'segment',16)]:
        if (root/'values.csv').exists():
            samples=audit(root,span);predict(root,samples)
            if (root/'dense_values.csv').exists():
                dense=root/'dense_cv';dense.mkdir(exist_ok=True)
                table={(int(row['seed']),int(row['candidate'])):row for row in read(root/'dense_values.csv')}
                for key in ('contrast','base'):
                    target=root/f'dense_{key}_only';target.mkdir(exist_ok=True)
                    control=[{**r,key:float(table[r['seed'],r['candidate']][key])} for r in samples]
                    predict(target,control)
                for row in samples:
                    pair=table[row['seed'],row['candidate']];assert float(pair['q'])==row['q']
                    for k in ('pos','neg','base','contrast','xyz','rot','grip'):row[k]=float(pair[k])
                predict(dense,samples)
        if (root/'test.csv').exists():test(root)
