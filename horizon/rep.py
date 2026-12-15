from pathlib import Path
import csv,hashlib,time
import torch,numpy as np

root=Path('horizon/rep');previous=Path('pcsd/segment')
names=['base','sft','opsd','soft_success','route','grpo']

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def records(path):
    if not path.exists():return []
    with path.open() as f:return list(csv.DictReader(f))

def save(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    tmp.replace(path)

def distill(b,mask,name,folder,teacher=None,hard=False):
    start=time.monotonic();h=b['h'];w=b['w'];old=b['z'].log_softmax(-1).detach()
    target=(b['pos'] if teacher is None else teacher).log_softmax(-1).detach()
    assert mask.any() and not target.requires_grad
    selected=w*mask;selected=selected/selected.sum()
    def kl(p,q):return (p.exp()*(p-q)).sum(-1).mean(1)
    delta=torch.zeros((256,4096),device=h.device,requires_grad=True)
    opt=torch.optim.Adam([delta],lr=1e-5);trace=[]
    def logp(scale):return (b['z']+h@(scale*delta.T)).log_softmax(-1)
    for step in range(65):
        cur=logp(1.);trust=(w*kl(old,cur)).sum()
        if hard:per=-cur.gather(-1,(b['ids'].long()-31744)[...,None]).squeeze(-1).mean(1)
        else:per=kl(cur,target)
        task=(per*selected).sum();loss=task+.1*trust
        assert torch.isfinite(loss)
        trace.append(dict(arm=name,step=step,loss=task.item(),kl=trust.item(),norm=delta.norm().item()))
        if step==64:break
        opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        def at(x):return (w*kl(old,logp(x))).sum().item()
        lo=0.;hi=1.
        if at(1.)<=.006:lo=1.
        else:
            for _ in range(19):
                mid=(lo+hi)/2
                if at(mid)>.006:hi=mid
                else:lo=mid
        out=lo*delta.detach();assert torch.isfinite(out).all() and at(lo)<=.006001
        save(folder/f'{name}_train.csv',trace)
        row=dict(arm=name,rows=int(mask.sum()),updates=64,scale=lo,kl=at(lo),norm=out.norm().item(),seconds=time.monotonic()-start)
        print('trained',row);save(folder/f'{name}_update.csv',[row])
        return out.cpu()

def run_panel(folder,arms,weights,spec,width,cap=520):
    import evaluate as ev
    ev.names=arms;ev.out=folder/'test';ev.out.mkdir(parents=True,exist_ok=True);ev.cap=cap
    path=folder/'episodes.csv';rows=records(path);assert weights.shape==(len(arms),256,4096)
    assert not weights.requires_grad and torch.isfinite(weights).all()
    assert len({s for _,ss in spec for s in ss})==sum(len(ss) for _,ss in spec)
    for r in rows:assert sha(ev.out/f"{r['seed']}_{r['arm']}.npz")==r['sha256']
    pi=ev.Native()
    for k,ss in spec:
        es=[]
        try:
            for i in range(0,len(ss),width):
                seeds=ss[i:i+width];done=[r for r in rows if int(r['seed']) in seeds]
                if done:
                    assert {(int(r['seed']),r['arm']) for r in done}=={(s,a) for s in seeds for a in arms};continue
                while len(es)<len(seeds)*len(arms):es.append(ev.env(k))
                rows+=ev.evaluate(pi,es,k,seeds,weights);save(path,rows)
        finally:
            for e in es:e.close()
    assert len(rows)==len(arms)*sum(len(ss) for _,ss in spec) and len({r['layout'] for r in rows})*len(arms)==len(rows)

def main():
    import optimize as fit
    fit.root=root;fit.segment=True;ck=root/'ck';ck.mkdir(parents=True,exist_ok=True)
    files=sorted((previous/'raw').glob('t*.npz'));assert len(files)==8
    table={r['file']:r['sha256'] for r in records(previous/'manifest.csv')}
    # Research host holds raw data. Anchor expected hashes to the previous local manifest.
    for f in files:assert sha(f)==table[str(f)]
    b=fit.prepare(files);soft=ck/'soft_success.pt'
    if not soft.exists():
        ref=distill(b,b['y'].bool()|~b['y'].bool(),'repro_opsd',root)
        ref0=torch.load(previous/'ck/opsd.pt',weights_only=True)
        print('OPSD replay max error',float((ref-ref0).abs().max()))
        torch.testing.assert_close(ref,ref0,atol=1e-7,rtol=1e-4)
        out=distill(b,b['y'].bool(),'soft_success',root);torch.save(out,soft.with_suffix('.part'));soft.with_suffix('.part').replace(soft)
    tensors=[torch.zeros(256,4096)];meta=[]
    for arm in names[1:]:
        f=soft if arm=='soft_success' else previous/'ck'/f'{arm}.pt'
        if f!=soft:assert sha(f)==table[str(f)]
        tensors.append(torch.load(f,weights_only=True));meta.append(dict(arm=arm,path=str(f),sha256=sha(f)))
    assert not records(root/'weights.csv') or records(root/'weights.csv')==meta
    save(root/'weights.csv',meta);del b
    run_panel(root,names,torch.stack(tensors).cuda(),[(k,list(range(94100+100*k,94104+100*k))) for k in range(3)],4)

if __name__=='__main__':main()
