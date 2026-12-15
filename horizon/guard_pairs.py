"""Audit committed guard batches and recompute paired contrasts from the manifest."""
import os,sys
from itertools import product
from pathlib import Path
from draw_check import audit, test, sha, save, read, out

arms=('base','sft','fwd','matched','kl','whole','prefix','shuffled')
comparisons=[('kl',a) for a in ('matched','fwd','sft','base')]+[('prefix',a) for a in ('shuffled','whole','kl')]
groups={'all':(0,1,2),'source':(0,1),'transfer':(2,),'task0':(0,),'task1':(1,)}


def layout_table(rows,first,names):
    assert 0<len(rows)<=96 and len(rows)%16==0
    seeds=[first+100*k+j for k in range(3) for j in range(4)][:len(rows)//8]
    assert [(int(r['seed']),r['arm']) for r in rows]==list(product(seeds,names))
    assert len({r['sha256'] for r in rows})>0
    for key in ('initial','layout'):
        assert len({r[key] for r in rows})==len(seeds)
        for s in seeds:assert len({r[key] for r in rows if int(r['seed'])==s})==1
    assert all(int(r['task'])==(int(r['seed'])-first)//100 and r['ok'] in ('0','1') for r in rows)
    return {(int(r['seed']),r['arm']):int(r['ok']) for r in rows}


def estimate(table,first,contrasts):
    for group,tasks in groups.items():
        seeds=[first+100*k+j for k in tasks for j in range(4)]
        if any((s,'base') not in table for s in seeds):continue
        for a,b in contrasts:
            v=[table[s,a]-table[s,b] for s in seeds];n=len(v);net=sum(v)
            discord=n-v.count(0)
            p=sum(abs(sum(signs))>=abs(net) for signs in product((-1,1),repeat=discord))/2**discord
            yield dict(group=group,arm=a,reference=b,n=n,wins=v.count(1),losses=v.count(-1),ties=v.count(0),
                       delta=net/n,p_exact=p,minimum_delete_net=min(net-x for x in v))


def compare(rows,path):
    ref=read(path)
    for r in rows:
        q,=[x for x in ref if all(x[k]==r[k] for k in ('group','arm','reference'))]
        assert all(float(q[k])==r[k] for k in ('n','wins','losses','ties','delta','p_exact'))


def check():
    root=Path('horizon/prefix_paths');rows=read(root/'batches/episodes_64.csv')
    assert sha(root/'batches/episodes_64.csv')=='fdb5b046dfe43da5c0027816f04e06ab41617e5c6ef6db59118303b36d158302'
    names=('base','sft','logged_fwd','logged_hard','fresh_fwd','fresh_hard','guided_fwd','guided_hard')
    val=list(estimate(layout_table(rows,102100,names),102100,[('guided_fwd','fresh_fwd')]))
    assert len(val)==3 and val[0]['p_exact']==.375 and val[0]['minimum_delete_net']==2
    compare(val,root/'pairs_partial.csv')
    for bad in (rows[:-1],rows[::-1],[dict(rows[0],initial='mismatch'),*rows[1:]],[dict(rows[0],ok='2'),*rows[1:]]):
        try:layout_table(bad,102100,names)
        except AssertionError:continue
        raise AssertionError('invalid layout accepted')
    equal={(103100+100*k+j,a):1 for k in range(3) for j in range(4) for a in arms}
    trial=list(estimate(equal,103100,comparisons));assert len(trial)==35 and all(r['p_exact']==1 for r in trial)
    print('verified source contrasts, malformed layouts rejected, all-tie control passed')


def main():
    root=Path('horizon/prefix_guard');src=root/'episodes.csv'
    assert sha(root/'weights.csv')=='cbb35da643bd0b643300c7b6d305b5c55f30c374c603c7a5688fa2fee465dd37'
    assert sha(root/'replay_summary.csv')=='3079dbb62367b5c4f754cd9dc0fccf3664de993d09241010cc624c19caa174d9'
    stamp=sha(src);rows=read(src);n=len(rows);tab=layout_table(rows,103100,arms)
    result=list(estimate(tab,103100,comparisons))
    if result:compare(result,root/('pairs.csv' if n==96 else 'pairs_partial.csv'))
    assert sha(src)==stamp
    audit('prefix_guard');assert sha(src)==stamp
    draws=read(out/f'prefix_guard_{n}.csv');assert len(draws)==n
    for e,d in zip(rows,draws):
        assert (e['seed'],e['arm'],stamp,7*int(e['n']))==(d['seed'],d['arm'],d['manifest'],int(d['tokens']))
    for name,items in [('episodes',rows),('contrasts',result)]:
        if not items:continue
        dest=root/f'{name}_{n}.csv'
        if dest.exists():assert read(dest)==[{k:str(v) for k,v in r.items()} for r in items]
        else:save(dest,items)
        print(name,len(items),sha(dest))
    if n==96:print(result[0])


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and sys.argv[1:] in (['--check'],['--audit'])
    test()
    if sys.argv[1]=='--check':check()
    else:main()
