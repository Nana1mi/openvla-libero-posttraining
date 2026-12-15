"""Independent per-layout comparisons on completed, audited prefix panels."""
from itertools import product
from pathlib import Path
import sys
from verify import read,sha,save

root=Path('horizon/prefix_paths');folder=root/'batches'
names=['base','sft','logged_fwd','logged_hard','fresh_fwd','fresh_hard','guided_fwd','guided_hard']
contrasts=[('guided_fwd',a) for a in ('fresh_fwd','logged_fwd','guided_hard','sft','base','logged_hard')]
contrasts.append(('guided_hard','fresh_hard'))


def stats(rows,tasks):
    seeds=[102100+100*k+i for k in tasks for i in range(4)]
    assert [(int(r['seed']),r['arm']) for r in rows]==list(product(seeds,names))
    assert all(int(r['task'])==(int(r['seed'])-102100)//100 and r['ok'] in ('0','1') for r in rows)
    for k in ('initial','layout'):
        assert len({r[k] for r in rows})==len(seeds)
        assert all(len({r[k] for r in rows if int(r['seed'])==s})==1 for s in seeds)
    y={(int(r['seed']),r['arm']):int(r['ok']) for r in rows};result=[]
    for a,b in contrasts:
        v=[y[s,a]-y[s,b] for s in seeds];n=len(v);net=sum(v)
        p=sum(abs(sum(i*j for i,j in zip(signs,v)))>=abs(net) for signs in product((-1,1),repeat=n))/2**n
        result.append(dict(arm=a,reference=b,n=n,wins=v.count(1),losses=v.count(-1),ties=v.count(0),
            delta=net/n,p_exact=p,minimum_delete_net=min(net-x for x in v)))
    return result


def unit():
    rows=[dict(seed=str(102100+100*k+j),arm=a,initial=str((k,j)),layout=str((j,k)),task=str(k),
               ok=str(int(a=='guided_fwd'))) for k,j,a in product(range(2),range(4),names)]
    good=stats(rows,[0,1]);assert good[0]['p_exact']==2/256 and good[-1]['p_exact']==1
    for bad in (rows[:-1],rows+rows[-1:],rows[1:]+rows[:1],[dict(rows[0],task='2'),*rows[1:]],
                [dict(rows[0],initial='bad'),*rows[1:]]):
        try:stats(bad,[0,1])
        except AssertionError:continue
        raise AssertionError('invalid group accepted')


def audit(n):
    assert n in (32,64,96)
    snap=folder/f'episodes_{n}.csv';rows=read(snap)
    assert len(rows)==n and rows==read(root/'episodes.csv')[:n]
    assert sha(folder/'episodes_32.csv')=='a9c4e35627042f0f5db836f487c5f480678af250206bdaa235dee739e0d9dd96'
    for end in range(16,n+1,16):
        assert read(folder/f'episodes_{end}.csv')==rows[:end]
        checks=read(folder/f'draws_{end}.csv');assert len(checks)==16
        for r,d in zip(rows[end-16:end],checks):
            assert all(r[k]==d[k] for k in ('seed','arm','n','ok','sha256'))
            assert int(d['tokens'])==int(r['n'])*7 and float(d['max_cdf_gap'])<2e-6
    jobs=[('task0',[0])]
    if n>=64:jobs.extend([('task1',[1]),('source',[0,1])])
    if n==96:jobs.append(('transfer',[2]))
    paired=read(root/('pairs.csv' if n==96 else 'pairs_partial.csv'))
    for group,tasks in jobs:
        results=stats([r for r in rows if int(r['task']) in tasks],tasks)
        for row in results:
            ref,=[r for r in paired if (r['group'],r['arm'],r['reference'])==(group,row['arm'],row['reference'])]
            for key in ('n','wins','losses','ties','delta','p_exact'):assert float(ref[key])==row[key]
        dst=folder/f'contrasts_{group}.csv'
        if dst.exists():assert read(dst)==[{k:str(v) for k,v in r.items()} for r in results]
        else:save(dst,results)
        print(group,results[0],sha(dst))


if __name__=='__main__':
    unit();audit(int(sys.argv[1]))
