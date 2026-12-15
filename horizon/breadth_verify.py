"""Reconstruct supervision and shared support drift independently of the optimizer."""
import os,sys
from pathlib import Path
import numpy as np
import torch
from verify import read,save,sha


def verify(mode):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    folder=Path('horizon/breadth_heads')/mode
    source=Path('horizon/breadth')
    assert sha(source/'design.csv')=='83a988bd7c8203afc4f3d61f67d210824c00898fb47c65b4babd0dd593714ad7'
    for r in read(folder/'source.csv'):assert sha(Path(r['path']))==r['sha256']
    old=mode=='rehearsal';pool=Path('horizon/expand') if old else source
    episodes=read(pool/'episodes.csv');assert len(episodes)==(64 if old else 128)
    split={(int(r['seed'])-(9000 if old else 0),int(r['rep'])):r for r in read(source/'design.csv') if not old or r['block']=='0'}
    key=lambda r:(int(r['seed']),int(r['rep']))
    assert len(split)==len(episodes) and set(split)==set(map(key,episodes))
    heads=read(folder/'updates.csv');groups=read(folder/'groups.csv')
    assert [r['name'] for r in heads]==[f'{a}_{f}' for a in ('w2','d2','d4','ws','ds') for f in range(2)]
    assert len(groups)==5*len(episodes)
    ws=[];masks=[];records=[]
    for row in heads:
        name=row['name'];arm,f=name.split('_');method='sft' if arm.endswith('s') else 'grpo'
        p=folder/(name+'.pt');assert str(p)==row['path'] and sha(p)==row['sha256']
        trace=folder/name/f'{method}_trace.csv';assert sha(trace)==row['trace'] and row['arm']==method
        assert [int(r['step']) for r in read(trace)]==list(range(65))
        w=torch.load(p,weights_only=True,map_location='cpu');assert w.shape==(256,4096) and torch.isfinite(w).all()
        assert abs(float(w.norm())-float(row['norm']))<1e-6 and int(row['steps'])==64
        ws.append(w);keep=[r for r in episodes if split[key(r)]['wide' if arm[0]=='w' else 'deep']==f]
        labels={key(r):r for r in groups if r['arm']==arm and r['fold']==f}
        assert set(labels)==set(map(key,keep)) and len(keep)*2==len(episodes)
        used=0
        for r in keep:
            a=labels[key(r)]
            assert all(a[t]==r[u] for t,u in [('task','task'),('y','ok'),('steps','n'),('frames','frames')])
            if method=='sft':
                assert a['adv']=='';used+=int(r['ok']);continue
            peers=[t for t in keep if t['seed']==r['seed'] and (arm=='d4' or split[key(t)]['wide']==split[key(r)]['wide'])]
            assert len(peers)==(4 if arm=='d4' else 2)
            p=sum(int(t['ok']) for t in peers)/len(peers)
            adv=(int(r['ok'])-p)/((p*(1-p))**.5+1e-8)
            assert abs(float(a['adv'])-adv)<1e-7;used+=int(adv!=0)
        assert used==int(row['used']) and len(keep)==int(row['episodes'])
        assert sum(int(r['n']) for r in keep)==int(row['actions']) and sum(int(r['frames']) for r in keep)==int(row['frames'])
        masks.append([key(r) in labels for r in episodes])
    m=np.array(masks);assert (m[::2]==~m[1::2]).all() and (m[2:4]==m[4:6]).all()
    stack=torch.stack(ws)
    for i,r in enumerate(episodes):
        path=Path(r['file']);assert sha(path)==r['sha256']
        with np.load(path,allow_pickle=False) as x:
            z=torch.from_numpy(x['logits'][x['idx']]).float();h=torch.from_numpy(x['hidden']).float()
        lp=z.log_softmax(-1);q=(z[None]+torch.matmul(h.flatten(0,1),stack.transpose(1,2)).reshape(10,*z.shape)).log_softmax(-1)
        kl=(lp.exp()*(lp-q)).sum(-1).mean((1,2));tv=.5*(lp.exp()-q.exp()).abs().sum(-1).mean((1,2))
        for j,a in enumerate(heads):
            records.append(dict(name=a['name'],seed=r['seed'],rep=r['rep'],selected=int(m[j,i]),kl=float(kl[j]),tv=float(tv[j])))
    summary=[]
    for j,a in enumerate(heads):
        rows=records[j::10];assert all(r['name']==a['name'] for r in rows)
        stats={tag+'_'+k:float(np.mean([r[k] for r in rows if keep is None or r['selected']==keep]))
               for tag,keep in [('train',1),('unused',0),('pool',None)] for k in ('kl','tv')}
        for k in ('kl','tv'):assert abs(stats['train_'+k]-float(a[k]))<1e-6
        summary.append(dict(name=a['name'],**stats));print(summary[-1])
    for name,rows in [('per_episode',records),('verified',summary)]:
        dest=folder/(name+'.csv')
        if dest.exists():assert read(dest)==[{k:str(v) for k,v in r.items()} for r in rows]
        else:save(dest,rows)
    print('verified breadth training',mode,len(heads),sha(folder/'verified.csv'))


if __name__=='__main__':
    assert sys.argv[1] in ('rehearsal','new')
    verify(sys.argv[1])
