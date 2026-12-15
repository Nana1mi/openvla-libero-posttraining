"""Capture last-block inputs only after exact replay of each logged active slot."""
import os,sys
from pathlib import Path
import numpy as np
import torch
from block_data import root,table,batches,tasks,read,save,sha


class Taps:
    def __init__(self,ln,proj):
        self.modules=(ln,proj);self.parts=[[],[]];self.handles=[]

    def __enter__(self):
        def hook(module,args,out):
            x,=args
            assert x.ndim==3 and x.shape[0]==16 and x.shape[-1]==4096
            self.parts[self.modules.index(module)].append(x[:,-1].clone())
        for module in self.modules:self.handles.append(module.register_forward_hook(hook))
        return self

    def __exit__(self,*exc):
        for h in self.handles:h.remove()

    def take(self,live):
        assert all(len(v)==7 for v in self.parts)
        data={k:torch.stack(v,1).cpu()[live].contiguous() for k,v in zip(('residual','attention'),self.parts)}
        self.parts=[[],[]]
        return data


def verify_batch(b,data,ids,h,z):
    ix=b['live']; assert set(data)=={'residual','attention'}
    for x in data.values():
        assert x.shape==(len(ix),7,4096) and x.dtype==torch.bfloat16 and torch.isfinite(x).all()
    for key,actual in [('ids',ids),('h',h),('z',z)]:
        np.testing.assert_array_equal(actual[ix],b[key][ix],err_msg=f"{key} {b['task']} {b['step']}")


def unit():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    b=next(x for x in batches(table('expand')) if len(x['live'])<16)
    live=b['live'];pad=next(i for i in range(16) if i not in live)
    ln,proj=torch.nn.Identity(),torch.nn.Identity()
    with Taps(ln,proj) as hook:
        for j in range(7):
            x=torch.arange(16).view(16,1,1).expand(-1,3 if j==0 else 1,4096).bfloat16().clone()
            x[:,-1]+=j*16;ln(x);proj(-x)
        data=hook.take(live)
        expected=torch.tensor(live)[:,None]+16*torch.arange(7)[None,:]
        assert torch.equal(data['residual'][:,:,0].long(),expected)
        assert torch.equal(data['attention'],-data['residual'])
    ln(x);proj(x);assert hook.parts==[[],[]]
    args=[b[key].copy() for key in ('ids','h','z')]
    for value in args:value[pad]=0
    verify_batch(b,data,*args)
    for value in args:
        prior=value[live[0]].copy();value[live[0]]=0
        try:verify_batch(b,data,*args)
        except AssertionError:pass
        else:raise AssertionError('invalid active replay accepted')
        value[live[0]]=prior
    print('passed hook ordering, padding, teardown and three negative replay tests',len(live))


def setup(pool):
    folder=root/pool;cache=folder/'cache';cache.mkdir(exist_ok=True,parents=True)
    files=[Path(__file__),Path('horizon/block_data.py'),Path('horizon/expand.py'),Path('horizon')/pool/'episodes.csv',
           Path('native/policy.py'),Path('native/model/config.json'),Path('native/model/model.safetensors.index.json'),
           root/(pool+'_slots.csv')]
    meta=[dict(path=str(f),sha256=sha(f)) for f in files];src=folder/'source.csv'
    if src.exists():assert read(src)==meta
    else:save(src,meta)
    dest=folder/'index.csv';rows=read(dest) if dest.exists() else []
    assert set(cache.iterdir())=={cache/f'{i:04d}.pt' for i in range(len(rows))}
    return cache,dest,rows,read(files[-1])


@torch.inference_mode()
def capture(pool):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-REPLACE-WITH-YOUR-UUID'
    from policy import Native
    source=table(pool);cache,dest,rows,plan=setup(pool);pi=Native();layers=pi.lm.model.layers
    assert len(layers)==32 and layers[-1].post_attention_layernorm.variance_epsilon==1e-6
    with Taps(layers[-1].input_layernorm,layers[-1].self_attn.o_proj) as hook:
        for i,b in enumerate(batches(source)):
            path=cache/f'{i:04d}.pt'; live=b['live']
            assert int(plan[i]['batch'])==i and int(plan[i]['live_mask'])==sum(1<<int(j) for j in live)
            assert all(int(plan[i][k])==b[k] for k in ('offset','task','step'))
            if i<len(rows):
                assert rows[i]==dict(**plan[i],sha256=sha(path))
                continue
            assert not path.exists();pi.ids=pi.prompt(tasks[b['task']][1])
            _,ids,_,z,h=pi.act(b['rgb'],b['u'])
            data=hook.take(live);verify_batch(b,data,ids,h,z)
            tmp=path.with_suffix('.part');torch.save(data,tmp);tmp.replace(path)
            rows.append(dict(**plan[i],sha256=sha(path)));save(dest,rows)
            if i%20==0:print('captured',pool,i,len(live),flush=True)
    assert len(rows)==len(plan) and sum(int(r['active']) for r in rows)==sum(int(r['frames']) for r in source)
    print('completed capture',pool,len(rows),sha(dest))


if __name__=='__main__':
    if sys.argv[1:]==['--check']:unit()
    elif sys.argv[1:] in (['--capture','expand'],['--capture','breadth']):capture(sys.argv[2])
    else:raise ValueError(sys.argv)
