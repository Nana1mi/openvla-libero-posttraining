"""Cross sign balance with absolute coefficient mass, using unchanged KL weights."""
import fcntl,os,sys
from pathlib import Path
import torch
from duration_fit import root,source,labels,batch,train,fixed,read,save,sha
from duration_check import check_labels

dest=root/'scale'
arms=('shrink','restore')


def plan(spec,f):
    ix,rows=labels(spec,f)
    for r in rows:
        factor=(1+r['c'])/2
        r.update(shrink=r['episode']*factor,restore=r['mass']/factor)
    def totals(a):
        pos=sum(max(0,r[a]) for r in rows);neg=sum(max(0,-r[a]) for r in rows)
        return pos+neg,pos/neg
    e,m,s,t=map(totals,('episode','mass','shrink','restore'))
    assert abs(e[0]-t[0])<1e-10 and abs(m[0]-s[0])<1e-10
    assert abs(e[1]-s[1])<1e-10 and abs(m[1]-t[1])<1e-10
    print('total and ratio',f,e,m,s,t,flush=True)
    return ix,rows


def main(fit):
    check_labels();pool,spec,data=source('rehearsal')
    assert sha(root/'updates.csv')=='a05a5ba28d533c38ebcdf58776ad63c07d673b06d3a636ba3a55bbc9fa75ff33'
    files=[Path(__file__),root/'source.csv',root/'updates.csv',root/'labels.csv',pool/'episodes.csv']
    fixed(dest/'source.csv',[dict(path=str(p),sha256=sha(p)) for p in files])
    plans=[plan(spec,f) for f in (0,1)]
    fixed(dest/'labels.csv',[r for _,rows in plans for r in rows])
    if not fit:return
    table=dest/'updates.csv';done=read(table) if table.exists() else []
    jobs=[(a,f) for a in arms for f in (0,1)]
    assert [r['name'] for r in done]==[f'{a}_{f}' for a,f in jobs[:len(done)]]
    for j,(a,f) in enumerate(jobs):
        name=f'{a}_{f}';folder=dest/name;folder.mkdir(exist_ok=True)
        path=folder/'delta.pt';trace=folder/'grpo_trace.csv'
        if j<len(done):
            assert sha(path)==done[j]['sha256'] and sha(trace)==done[j]['trace'];continue
        assert not path.exists() and not trace.exists()
        ix,rows=plans[f];b=batch(spec,data,ix,{i:r[a] for i,r in zip(ix,rows)})
        b['grpo']=b['adv'];head,row=train(b,'grpo',folder)
        tmp=path.with_suffix('.part');torch.save(head,tmp);tmp.replace(path)
        done.append(dict(name=name,path=str(path),sha256=sha(path),trace=sha(trace),**row))
        save(table,done);print('trained',name,row,flush=True)
    print('complete',len(done),sha(table))


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    assert sys.argv[1:] in (['--check'],['--fit'])
    dest.mkdir(exist_ok=True);lock=(dest/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    main(sys.argv[1]=='--fit')
