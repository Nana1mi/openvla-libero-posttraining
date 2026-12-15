"""Matched full-batch updates on logged OpenVLA action prefixes."""
import math, os, sys, time
from pathlib import Path
import torch
from block31 import root, seed, initial, frozen, replay
from block_data import table, read, save, sha
from full_groups import prepare, full_episode

methods = ['sft', 'grpo']
uuid = 'GPU-REPLACE-WITH-YOUR-UUID'


def baseline():
    a = torch.empty(32,4096)
    torch.nn.init.kaiming_uniform_(a,a=math.sqrt(5),generator=torch.Generator().manual_seed(seed))
    return dict(a=a,b=torch.zeros(256,32))


def batch(device):
    data, groups = prepare(table('expand'),4,full_episode)
    assert len(groups)==64 and sum(r['ok'] for r in groups)==29
    b = {k:torch.as_tensor(v,dtype=torch.float32,device=device) for k,v in data.items()}
    assert len(b['w'])==3330 and abs(float(b['w'].sum())-1)<1e-6
    assert abs(float(b['w']@b['adv']))<1e-6 and b['adv'].abs().max()>0
    b['old']=b['z'].log_softmax(-1)
    b['idx']=(b['ids'].long()-31744).unsqueeze(-1)
    return b


def loss(b,shift,method):
    old=b['old'];cur=(b['z']+shift).log_softmax(-1)
    def avg(v):return b['w']@v.mean(1)
    def pick(v):return v.gather(-1,b['idx']).squeeze(-1)
    trust=avg((old.exp()*(old-cur)).sum(-1))
    if method=='sft':
        task=-avg(pick(cur)*b['y'][:,None])/(b['w']@b['y'])
    else:
        assert method=='grpo'
        ratio=(pick(cur)-pick(old)).exp();adv=b['adv'][:,None]
        task=-avg(torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv))
    return task,trust


def delta(b,par):
    if 'a' in par:return (b['h']@par['a'].T)@par['b'].T
    return replay(b['residual'],b['attention'],b['weights'],par)-b['anchor']


def fit(b,location,method):
    start=time.monotonic();device=b['w'].device
    init=baseline() if location=='rows' else initial()
    par={k:v.detach().to(device).requires_grad_() for k,v in init.items()}
    size=sum(v.numel() for v in par.values())
    assert size==dict(rows=139264,internal=139776)[location]
    opt=torch.optim.Adam(list(par.values()),lr=.0005);trace=[]
    for step in range(65):
        shift=delta(b,par);task,kl=loss(b,shift,method)
        objective=task+.1*kl
        assert torch.isfinite(objective)
        trace.append(dict(step=step,loss=task.item(),trust=kl.item(),
                          **{k:v.detach().norm().item() for k,v in par.items()}))
        if step==64:break
        opt.zero_grad();objective.backward()
        if step==0:
            assert not shift.any()
            for k,v in par.items():assert bool(v.grad.any())==k.endswith('b')
        opt.step()
    assert kl.item()>0 and task.item()<trace[0]['loss']
    info=dict(method=method,location=location,params=size,steps=64,seed=seed,lr=.0005,
              raw_kl=kl.item(),raw_loss=task.item(),seconds=time.monotonic()-start)
    return {k:v.detach().cpu() for k,v in par.items()},trace,info


def check_files(folder,extra):
    files=[Path(__file__),*[root.parent/(k+'.py') for k in ('block31','block_data','full_groups','expand','verify')],
           root.parent/'expand/episodes.csv',*extra]
    source=[dict(path=str(f),sha256=sha(f)) for f in files]
    folder.mkdir(exist_ok=True);p=folder/'source.csv'
    if p.exists():assert read(p)==source
    else:save(p,source)


def train(location):
    cpu=location=='rows';folder=root/location
    assert os.environ['CUDA_VISIBLE_DEVICES']==('-1' if cpu else uuid)
    if cpu:assert torch.get_num_threads()<=2
    else:assert location=='internal' and not torch.backends.cuda.matmul.allow_tf32
    b=batch('cpu' if cpu else 'cuda');extra=[]
    if not cpu:
        from block_cache import attach
        extra=attach(b)
    check_files(folder,extra)
    dest=folder/'updates.csv';rows=read(dest) if dest.exists() else []
    assert [r['method'] for r in rows]==methods[:len(rows)]
    for j,m in enumerate(methods):
        ck=folder/(m+'.pt');log=folder/(m+'.csv')
        if j<len(rows):
            assert sha(ck)==rows[j]['sha256'] and sha(log)==rows[j]['trace'];continue
        assert not ck.exists() and not log.exists()
        params,trace,info=fit(b,location,m)
        tmp=ck.with_suffix('.part');torch.save(params,tmp);tmp.replace(ck);save(log,trace)
        rows.append(dict(**info,sha256=sha(ck),trace=sha(log)));save(dest,rows)
        print(rows[-1],flush=True)
    print('finished',location,len(rows),sha(dest))


if __name__=='__main__':
    assert sys.argv[1:] in (['rows'],['internal'])
    train(sys.argv[1])
