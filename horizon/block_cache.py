"""Reindex captured activations by (trajectory, step) and validate before fitting."""
from pathlib import Path
import os, sys
import torch
from block31 import root, frozen, replay, initial, read, save, sha
from block_fit import batch, uuid


def mapping(b):
    slots=root/'expand_slots.csv'
    assert sha(slots)=='fa32f2e9e7a5876fa1dea61a55cc5541b98e16925127f568c68925fe784edf94'
    lookup={(int(t),int(s)):i for i,(t,s) in enumerate(zip(b['traj'].tolist(),b['step'].tolist()))}
    rows=read(slots);pages=[]
    for j,row in enumerate(rows):
        assert int(row['batch'])==j
        ix=[lookup[int(row['offset'])+k,int(row['step'])] for k in range(16) if int(row['live_mask'])&(1<<k)]
        assert len(ix)==int(row['active']);pages.append(ix)
    assert sorted(i for page in pages for i in page)==list(range(3330)) and len(pages)==260
    return rows,pages


@torch.no_grad()
def attach(b):
    device=b['w'].device;folder=root/'expand';plan,pages=mapping(b)
    index=folder/'index.csv';src=folder/'source.csv';cache=folder/'cache'
    for r in read(src):assert sha(Path(r['path']))==r['sha256']
    index_rows=read(index);assert len(index_rows)==len(plan)
    x={k:torch.empty(3330,7,4096,dtype=torch.bfloat16) for k in ('attention','residual')}
    for j,(p,ix,r) in enumerate(zip(plan,pages,index_rows)):
        path=cache/f'{j:04d}.pt';assert r==dict(**p,sha256=sha(path))
        page=torch.load(path,map_location='cpu',weights_only=True);assert page.keys()==x.keys()
        for k,t in page.items():
            assert t.dtype==torch.bfloat16 and t.shape==(len(ix),7,4096) and torch.isfinite(t).all()
            x[k][ix]=t
    b.update({k:v.to(device=device,dtype=torch.float32) for k,v in x.items()})
    w={k:v.to(device) for k,v in frozen().items()};b['weights']=w
    r,a=b['residual'],b['attention'];base=replay(r,a,w);b['anchor']=base
    zero={k:v.to(device) for k,v in initial().items()}
    assert torch.equal(base,replay(r,a,w,zero)) and torch.isfinite(base).all()
    z=b['z'];raw=b['h']@w['head'].T
    # The logged LM head is BF16. Check it independently of the last-block reconstruction.
    diff=(raw-z).abs();bound=(raw.abs()*.0041+.0003)
    assert (diff<=bound).all(),(diff.max().item(),(diff-bound).max().item())
    kl=(b['old'].exp()*(b['old']-base.log_softmax(-1))).sum(-1)
    stats=[]
    for task in range(4):
        ix=b['task']==task;gap=kl[ix].mean().item()
        agree=(base[ix].argmax(-1)==z[ix].argmax(-1)).float().mean().item()
        stats.append(dict(task=task,frames=int(ix.sum()),raw_kl=gap,top1=agree,
                          max_logit_error=(base[ix]-z[ix]).abs().max().item(),
                          max_head_error=diff[ix].max().item(),index=sha(index)))
        print('cache',stats[-1],flush=True)
        assert gap<.01 and agree>.90
    output=folder/'replay.csv'
    if output.exists():assert read(output)==[{k:str(v) for k,v in r.items()} for r in stats]
    else:save(output,stats)
    return [Path(__file__),src,index,output]


if __name__=='__main__':
    assert sys.argv[1:]==['--check'] and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    b=batch('cpu');plan,pages=mapping(b)
    h=b['h'];z=b['z'];head=frozen()['head']
    # CPU check of the BF16-head bound using the entire archived pool.
    raw=h@head.T;d=(raw-z).abs();excess=d-raw.abs()*.0041-.0003
    print('mapped',len(plan),sum(map(len,pages)),float(d.max()),float(excess.max()),int((excess>0).sum()))
    assert excess.max()<=0
