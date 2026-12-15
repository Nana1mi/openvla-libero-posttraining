"""Compare prefix sensitivity and check distribution shifts on all three paths."""
import os
from pathlib import Path
import torch
from grip_cross import cache, panel, switch, read, store, sha, root
from path_train import arms, sources


@torch.no_grad()
def run():
    files=[panel/f'{name}.csv' for name in ('index','weights','updates')]
    assert [sha(f) for f in files]==['11f788598992adc3315307b870ce294d87328ec458bcc4802753bad852e5c722',
        '5a37ab98f3e39f76e14c1df0d8e14643f3c310a294501628965285df543cd551',
        '362cd96a11f78558ef499d74893ca75684751f871b78a1b7f88bfe001eefbbd0']
    index,weights,updates=map(read,files)
    assert [r['arm'] for r in updates]==[r['arm'] for r in weights]==arms[1:]
    b=cache(None);z,q,h,w=[torch.from_numpy(b[k]).double() for k in ('z','pos','h','w')]
    p0,p1=switch(z[:,:,6]),switch(q[:,:,6]);stats={}
    for name,i,j in [('logged_fresh',0,1),('fresh_guided',1,2),('logged_guided',0,2)]:
        a=p0[j]-p0[i];c=p1[j]-p1[i]
        stats[name+'_base']=a.abs();stats[name+'_subgoal']=c.abs();stats[name+'_avg']=((a+c)/2).abs()
        stats[name+'_same']=torch.from_numpy((b['ids'][i,:,:6]==b['ids'][j,:,:6]).all(1)).double()
    rows=[];offset=0
    for r in index:
        n=int(r['frames']);sl=slice(offset,offset+n);offset+=n
        rows.append(dict(seed=r['seed'],task=r['task'],frames=n,**{k:float(v[sl].mean()) for k,v in stats.items()}))
    totals={k:float(w@v) for k,v in stats.items()};assert offset==152
    for k,v in totals.items():assert abs(v-sum(r[k] for r in rows)/8)<1e-12
    cross=root/'cross/summary.csv';assert abs(float(read(cross)[0]['abs_via'])-totals['fresh_guided_avg'])<1e-12
    print(totals)
    old=z.log_softmax(-1);teacher=q.log_softmax(-1);results=[]
    def kl(p,r):return (p.exp()*(p-r)).sum(-1).mean(-1)@w
    before=kl(teacher,old)
    for a,u in zip(weights,updates):
        path=Path(a['path']);assert sha(path)==a['sha256']
        head=torch.load(path,map_location='cpu',weights_only=True).double()
        cur=(z+h@head.T).log_softmax(-1);trust=kl(old,cur);gain=before-kl(teacher,cur)
        assert 0<trust[0]<=.006001 and int(u['updates'])==64
        for j,s in enumerate(sources):
            assert abs(float(trust[j])-float(u['kl_'+s]))<1e-6
            assert abs(float(gain[j])-float(u['gain_'+s]))<3e-6
            results.append(dict(arm=a['arm'],source=s,kl=float(trust[j]),gain=float(gain[j]),
                command_tv=float(w@(switch(cur[j,:,6])-p0[j]).abs())))
    folder=root/'control'
    for name,data in [('layouts',rows),('summary',[totals]),('replay',results),
                      ('source',[dict(path=str(f),sha256=sha(f)) for f in files+[cross,Path(__file__)]])]:
        store(folder,name,data)


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    run()
