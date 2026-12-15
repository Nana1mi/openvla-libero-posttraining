"""CPU scan. No new rollout, no learned rewards. Indices are post-action, 1-based in CSV."""
from pathlib import Path
import os, numpy as np
from verify import read,save,sha
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
d=Path('horizon/transport_eval');out=Path('horizon/revision');out.mkdir(exist_ok=True)
assert sha(d/'episodes.csv')=='71577bbc9fae2be2c954d28fe928db0f7ffe5a72e9326f89cb2fa9682f630ea1'
events=[];stage=[];pairs=[]
def first(v):return int(v.argmax()+1) if v.any() else 0
for r in read(d/'episodes.csv'):
    f=d/'raw'/f"{r['seed']}_{r['arm']}.npz"
    assert sha(f)==r['sha256']
    h={k:r[k] for k in ['seed','task','method','goal']}
    with np.load(f,allow_pickle=False) as a:
        c=a['contact'].astype(bool);p=a['post'].astype(bool);z=a['positions'];im=a['imagesha']
        assert len(c)==192 and z.shape==(193,2,3)
        i=int(r['goal']=='B')
        dist=np.linalg.norm(z[1:,i]-z[0,i],axis=-1)
        assert first(c[:,i])==int(r['hit_at']) and first(p[:,i])==int(r['target_at'])
        stage.append(dict(**h,first=int(r['first']),touch=int(c[:,i].any()),other=int(c[:,1-i].any()),move=int(dist.max()>=.05),lift=int((z[1:,i,2]-z[0,i,2]).max()>=.03),placed=int(p[:,i].any()),end=int(p[-1,i])))
        for j,obj in enumerate('AB'):
            v=c[:160,j]
            run=np.diff(np.r_[0,v.astype(int),0])
            start=np.flatnonzero(run==1);stop=np.flatnonzero(run==-1)
            assert len(start)==len(stop)
            for t in (0,64):
                x=v[t:t+64]
                dz=z[t+1:t+65,j]-z[t:t+64,j]
                vals=dict(truth=int(x.any()),recent=int(x[-8:].any()),last=int(bool(len(stop)) and t<stop[-1]<=t+64),
                    span=int(bool(len(stop)) and start[0]<t+64 and stop[-1]>t),
                    motion=int(np.linalg.norm(dz,axis=1).max()>=.001),
                    moved=int(np.linalg.norm(z[t+1:t+65,j]-z[t,j],axis=1).max()>=.005),
                    uniform=int(x[3::8].any()),edges=int(x[7::8].any()),
                    intervals=int(any(l<t+64 and u>t for l,u in zip(start,stop))))
                assert vals['truth']==vals['intervals']
                events.append(dict(**h,obj=obj,lo=t+1,hi=t+64,decision=160,runs=len(start),current=im[160],raw=r['sha256'],**vals))
            l,u=events[-2:]
            assert l['current']==u['current']
            if l['truth']!=u['truth']:pairs.append(dict(**h,obj=obj,current=l['current'],early=l['truth'],late=u['truth'],raw=r['sha256']))
assert len(events)==384 and len(stage)==96
def write(f,rows):
    if f.exists():assert read(f)==[{k:str(v) for k,v in r.items()} for r in rows]
    else:save(f,rows)
    print(f,len(rows),sha(f))
write(out/'stages.csv',stage);write(out/'windows.csv',events)
if pairs:write(out/'opposites.csv',pairs)
for k in ('2','3'):
    for m in ('base','plate','home'):
        rows=[r for r in stage if r['task']==k and r['goal']=='B' and r['method']==m]
        print(k,m,*[sum(r[x] for r in rows) for x in ('first','touch','other','move','lift','placed','end')])
print('opposites',len(pairs),'unique layouts',len({x['seed'] for x in pairs}),'early+',sum(p['early'] for p in pairs))
for meth in ('all','base'):
    rows=[r for r in events if meth=='all' or r['method']==meth]
    print(meth,len(rows),sum(r['truth'] for r in rows),'max runs',max(r['runs'] for r in rows))
    for k in vals:
        print(k,sum(r[k]>r['truth'] for r in rows),sum(r[k]<r['truth'] for r in rows))
