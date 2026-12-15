"""Recompute only the preregistered two source tasks, independently of the final panel."""
import sys
from collections import Counter
from pathlib import Path
from verify import read,save,sha

folder=Path('horizon/eight')
seeds=[101100+100*t+i for t in range(2) for i in range(4)]
groups=('orig','draw')
arms=['base']+[g+'_'+m for g in groups for m in ('sft','rev','teacher','fwd','scaled')]
choices=[('fwd','rev'),('scaled','rev'),('fwd','teacher'),('fwd','sft'),('fwd','base'),('scaled','base')]


def calculate(rows):
    assert len(rows)==88
    assert [(int(r['seed']),r['arm']) for r in rows]==[(s,a) for s in seeds for a in arms]
    for key in ('initial','layout'):
        assert len({r[key] for r in rows})==8
        assert all(len({r[key] for r in rows if int(r['seed'])==s})==1 for s in seeds)
    assert all(int(r['task'])==(int(r['seed'])-101100)//100 and r['ok'] in ('0','1') for r in rows)
    y={(int(r['seed']),r['arm']):int(r['ok']) for r in rows}
    totals=[dict(arm=a,n=8,ok=sum(y[s,a] for s in seeds)) for a in arms]
    stats=[]
    for left,right in choices:
        d=[[y[s,g+'_'+left]-y[s,'base' if right=='base' else g+'_'+right] for g in groups] for s in seeds]
        pairs=list(map(sum,d));obs=sum(pairs);dist=Counter({0:1})
        for x in pairs:
            new=Counter()
            for k,c in dist.items():
                new[k+x]+=c;new[k-x]+=c
            dist=new
        assert sum(dist.values())==256 and all(dist[-k]==v for k,v in dist.items())
        stats.append(dict(group='source',left=left,right=right,layouts=8,net_A=sum(v[0] for v in d),
                          net_B=sum(v[1] for v in d),delta=obs/16,wins=sum(v>0 for v in pairs),
                          losses=sum(v<0 for v in pairs),ties=pairs.count(0),opposite=sum(a*b<0 for a,b in d),
                          p_signflip=sum(c for k,c in dist.items() if abs(k)>=abs(obs))/256))
    return totals,stats


def test():
    rows=[dict(seed=str(s),task=str(i//4),arm=a,initial=str(s),layout=str(s),ok=str(int(a in ('orig_fwd','draw_fwd','draw_rev'))))
          for i,s in enumerate(seeds) for a in arms]
    _,stats=calculate(rows)
    assert stats[0]['delta']==.5 and stats[0]['net_A']==8 and stats[0]['net_B']==0
    assert stats[0]['p_signflip']==2/256 and stats[-1]['p_signflip']==1
    for bad in (rows[:-1],rows+[rows[0]],[rows[1],*rows[1:]],[dict(rows[0],task='2'),*rows[1:]]):
        try:calculate(bad)
        except AssertionError:continue
        raise AssertionError('invalid source accepted')
    print('verified exact distribution, null, incomplete, extra, duplicate and wrong-task cases')


def audit(final):
    snap=folder/'episodes_88.csv';rows=read(snap);assert rows[:66]==read(folder/'episodes_66.csv')
    assert sha(folder/'episodes_66.csv')=='fc2c6fa9843deb2c7e36dfd10d601b6e1460b2ea8cd9e1725627498b52b43a0a'
    assert rows==read(folder/'episodes.csv')[:88]
    draw=read(folder.parent/'draw_check/eight_88.csv')
    assert len(draw)==88 and {r['manifest'] for r in draw}=={sha(snap)}
    for d,r in zip(draw,rows):
        assert (d['seed'],d['arm'])==(r['seed'],r['arm']) and int(d['tokens'])==int(r['n'])*7
    totals,stats=calculate(rows)
    for name,items in [('source_counts',totals),('source_paired',stats)]:
        path=folder/(name+'.csv');wanted=[{k:str(v) for k,v in r.items()} for r in items]
        if path.exists():assert read(path)==wanted
        else:save(path,items)
        print(name,sha(path),flush=True)
    print([(r['arm'],r['ok']) for r in totals])
    for r in stats:print(r)
    if final:
        assert read(folder/'source_paired.csv')==[r for r in read(folder/'clustered.csv') if r['group']=='source']
        print('source contrasts match final panel')


if __name__=='__main__':
    assert sys.argv[1:] in (['--check'],['--source'],['--final'])
    test()
    if sys.argv[1]!='--check':audit(sys.argv[1]=='--final')
