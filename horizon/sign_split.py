"""Ablate one advantage sign after full-group normalization. CPU only."""
import os,sys,fcntl,math
from pathlib import Path
import torch
from breadth_train import source,assign,batch,read,save,sha
from risk_train import train
from pairing_fit import fixed
root=Path('horizon/sign_split')
modes=['rehearsal','new']

def fit(mode):
    pool,spec,data=source(mode)
    dest=root/mode
    dest.mkdir(exist_ok=True)
    prev=root.parent/'breadth_heads'/mode/'updates.csv'
    assert sha(prev)==['462082f206b9893f6519f92c848f2bd8d623cd6772aadd92bc12671242290d6c','fe2a9ae1769f8b230a597a44231f8d8cfbd18c6698c6d40e66107aecedb34235'][modes.index(mode)]
    files=[Path(__file__),prev,pool/'episodes.csv',root/'plan.md']+[root.parent/(s+'.py') for s in ('risk_train','breadth_train','pairing_fit')]
    fixed(dest/'source.csv',[dict(path=str(p),sha256=sha(p)) for p in files])
    table=dest/'updates.csv'
    done=read(table) if table.exists() else []
    labels=[]; jobs=[]
    for f in (0,1):
        ix,a,_=assign(spec,'d4',f)
        for i in ix:
            r=spec[i];group=[spec[j]['y'] for j in ix if spec[j]['seed']==r['seed']]
            assert len(group)==4
            p=sum(group)/4
            assert abs(a[i]-(r['y']-p)/(math.sqrt(p*(1-p))+1e-8))<1e-12
            labels.append(dict(fold=f,seed=r['seed'],rep=r['rep'],task=r['task'],ok=r['y'],adv=a[i],win=2*max(0,a[i]),fail=2*min(0,a[i])))
        for arm,sign in [('fail',-1),('win',1)]:
            weight={i:2*a[i] if sign*a[i]>0 else 0. for i in ix}
            assert abs(sum(map(abs,weight.values()))-sum(map(abs,a.values())))<1e-10
            jobs.append((arm+'_'+str(f),ix,weight))
    fixed(dest/'labels.csv',labels)
    assert [r['name'] for r in done]==[j[0] for j in jobs[:len(done)]]
    for j,(name,ix,adv) in enumerate(jobs):
        folder=dest/name;folder.mkdir(exist_ok=True)
        path=folder/'delta.pt';trace=folder/'grpo_trace.csv'
        if j<len(done):
            assert sha(path)==done[j]['sha256'] and sha(trace)==done[j]['trace']
            continue
        assert not path.exists() and not trace.exists()
        b=batch(spec,data,ix,adv);b['grpo']=b['adv']
        head,row=train(b,'grpo',folder)
        tmp=path.with_suffix('.part');torch.save(head,tmp);tmp.replace(path)
        done.append(dict(name=name,path=str(path),sha256=sha(path),trace=sha(trace),used=sum(v!=0 for v in adv.values()),**row))
        save(table,done);print(mode,done[-1],flush=True)
        del b
    print('verified fits',mode,len(done),sha(table))

if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2 and sys.argv[1:]==['--fit']
    root.mkdir(exist_ok=True)
    lock=(root/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for mode in modes:fit(mode)
