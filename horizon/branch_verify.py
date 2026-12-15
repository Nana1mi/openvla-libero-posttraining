"""Independent CPU replay of joint-mixture targets, groups and fitted policies."""
from pathlib import Path
import math
import torch
import numpy as np
from verify import read, save, sha

root = Path('horizon/branch')
pool = Path('horizon/expand/episodes.csv')
arms = ['sft', 'grpo', 'first', 'second', 'token', 'packet', 'hard_prefix']


def tv(a, b):
    return (a.exp()-b.exp()).abs().sum(-1)*.5


def replay(logits, ids):
    a, b = logits.double().log_softmax(-1)
    chosen = lambda q: q.gather(-1, ids[..., None]).squeeze(-1)
    ca, cb = chosen(a), chosen(b)
    joint = torch.logsumexp(torch.stack([ca.sum(1), cb.sum(1)]), 0)-math.log(2)
    odds = torch.zeros_like(ca)
    for d in range(1, 7):
        odds[:, d] = (ca[:, :d]-cb[:, :d]).sum(1)
    mass = torch.stack([odds, torch.zeros_like(odds)]).log_softmax(0)
    packet = torch.logsumexp(torch.stack([a, b])+mass[..., None], 0)
    token = torch.logsumexp(torch.stack([a, b]), 0)-math.log(2)
    torch.testing.assert_close(chosen(packet).sum(1), joint, atol=1e-10, rtol=0)
    assert tv(token, packet)[:, 0].max() < 1e-12
    return a, b, token, packet


@torch.no_grad()
def main():
    assert not torch.cuda.is_available()
    index, = read(root/'teacher_index.csv')
    for key, p in dict(source=pool, sha256=root/'teacher.npz', code=Path('horizon/branch.py'),
                       predict=Path('native/fit.py'), policy=Path('native/policy.py'),
                       tasks=Path('horizon/expand.py'), cost=root/'cost.csv', alignment=root/'alignment.csv').items():
        assert sha(p) == index[key]
    links = read(root/'alignment.csv')
    n = len(links)
    assert n == int(index['frames'])
    with np.load(root/'teacher.npz', allow_pickle=False) as f:
        data = {k:f[k] for k in f.files}
    assert data['q'].shape == (2,n,7,256) and np.isfinite(data['q']).all()
    weights, updates = read(root/'weights.csv'), read(root/'updates.csv')
    assert [r['arm'] for r in weights] == [r['arm'] for r in updates] == arms
    heads = {}
    for row, update in zip(weights, updates):
        key = row['arm']
        p = Path(row['path'])
        assert p == root/'ck'/(key+'.pt') and sha(p) == row['sha256']
        head = torch.load(p, map_location='cpu', weights_only=True).double()
        assert head.shape == (256,4096) and torch.isfinite(head).all()
        assert abs(float(head.norm())-float(update['norm'])) < 1e-5
        trace = read(root/(key+'_trace.csv'))
        assert [int(r['step']) for r in trace] == list(range(65)) and int(update['steps']) == 64
        assert all(math.isfinite(float(r[v])) for r in trace for v in ('loss','norm','trust'))
        heads[key] = head
    rows = read(pool)[32:]
    groups = read(root/'groups.csv')
    assert len(groups) == len(rows) == 32
    pos, details, fits = 0, [], []
    for i, (r,g) in enumerate(zip(rows,groups)):
        seed, rep, k = int(r['seed']), int(r['rep']), int(r['task'])
        assert (k,seed,rep) == (2+i//16,97300+100*(i//16)+(i%16)//4,i%4)
        assert all(g[key] == r[key] for key in ('task','seed','rep','ok','frames'))
        y = np.array([int(t['ok']) for t in rows if t['seed']==r['seed']])
        assert len(y)==4 and abs(float(g['weight'])-1/32)<1e-10
        assert abs(float(g['adv'])-(y[rep]-y.mean())/(y.std()+1e-8))<1e-9
        p = Path(r['file'])
        assert sha(p) == r['sha256']
        with np.load(p, allow_pickle=False) as x:
            ix = x['idx']
            sl = slice(pos,pos+len(ix))
            pos += len(ix)
            assert len(ix)==int(r['frames']) and int(x['post'][-1].all())==y[rep]
            pre, ids = x['pre'][ix], x['ids'][ix]
            for name, ref in dict(ids=ids, step=ix, pre=pre, seed=np.full(len(ix),seed), traj=np.full(len(ix),i)).items():
                np.testing.assert_array_equal(data[name][sl],ref)
            assert [tuple(map(int,[t[a] for a in ('task','seed','traj','step','done0','done1')])) for t in links[sl]] == [
                (k,seed,i,d,*flags) for d,flags in zip(ix,pre)]
            h = torch.from_numpy(x['hidden']).double()
            old = torch.from_numpy(x['logits'][ix]).double().log_softmax(-1)
        a,b,token,packet = replay(torch.from_numpy(data['q'][:,sl]),torch.from_numpy(ids).long()-31744)
        pred = {key:(old+h@head.T).log_softmax(-1) for key,head in heads.items()}
        for key, q in pred.items():
            fits.append(dict(arm=key,seed=seed,rep=rep,kl=float((old.exp()*(old-q)).sum(-1).mean()),tv=float(tv(old,q).mean())))
        for pending in (1,2):
            mask = (pre.sum(1)==2-pending)
            if not mask.any():continue
            dist = tv(token,packet)[mask]
            if pending==1:assert tv(a,b)[mask].max()==0 and dist.max()<1e-12
            details.append(dict(task=k,seed=seed,rep=rep,pending=pending,frames=int(mask.sum()),
                                teacher_gap=float(tv(a,b)[mask].mean()),target_gap=float(dist.mean()),
                                xyz=float(dist[:,:3].mean()),rot=float(dist[:,3:6].mean()),grip=float(dist[:,6].mean()),
                                fitted_gap=float(tv(pred['token'],pred['packet'])[mask].mean())))
    assert pos==n==sum(r['frames'] for r in details)
    costs=read(root/'cost.csv')
    assert len(costs)==4
    for k in (2,3):
        assert sum(int(r['frames']) for r in costs if int(r['task'])==k)==sum(r['frames']*r['pending'] for r in details if r['task']==k)
    for row in updates:
        assert int(row['frames'])==n
        for v in ('tv','kl'):
            assert abs(np.mean([r[v] for r in fits if r['arm']==row['arm']])-float(row[v]))<1e-6
        assert 0<float(row['kl'])<=.006001
    summary=[]
    for k in (2,3):
        for pending in (1,2):
            sub=[r for r in details if r['task']==k and r['pending']==pending]
            if not sub:continue
            count=sum(r['frames'] for r in sub)
            means={key:sum(r[key]*r['frames'] for r in sub)/count for key in ('teacher_gap','target_gap','xyz','rot','grip','fitted_gap')}
            summary.append(dict(task=k,pending=pending,frames=count,**means))
            print(summary[-1])
    for key,table in [('fits',fits),('gaps',details),('means',summary)]:
        path=root/('verified_'+key+'.csv')
        if path.exists():assert read(path)==[{k:str(v) for k,v in r.items()} for r in table]
        else:save(path,table)
    print('verified',len(heads),'heads',n,'aligned frames',sha(root/'updates.csv'))


if __name__=='__main__':main()
