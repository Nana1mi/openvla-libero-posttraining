"""Independent reconstruction and all-pairs sensitivity from per-episode scores."""
import math,sys
from itertools import combinations
from pathlib import Path
from verify import read,save,sha


def avg(x):return math.fsum(x)/len(x)


def cov(rows):
    y=[int(r['ok']) for r in rows];s=[float(r['score']) for r in rows]
    value=math.fsum((a-avg(y))*(b-avg(s)) for a,b in zip(y,s))/(len(rows)-1)
    pairs=[(y[i]-y[j])*(s[i]-s[j])/2 for i,j in combinations(range(len(rows)),2)]
    assert abs(avg(pairs)-value)<1e-10
    return value


def check(mode):
    root=Path('horizon');folder=root/'held_direction'/mode;old=mode=='rehearsal'
    src=root/('expand' if old else 'breadth')/'episodes.csv'
    for r in read(folder/'source.csv'):assert sha(Path(r['path']))==r['sha256']
    key=lambda r:(r['seed'],r['rep'])
    episodes={key(r):r for r in read(src)};assert len(episodes)==(64 if old else 128)
    groups=read(root/'breadth_heads'/mode/'groups.csv');data=read(folder/'scores.csv')
    assert len(data)==len(episodes)*10
    assert len({(key(r),r['arm'],r['fold']) for r in data})==len(data)
    used={(key(r),r['arm'],r['fold']) for r in groups}
    for r in data:
        e=episodes[key(r)]
        assert int(r['selected'])==int((key(r),r['arm'],r['fold']) in used)
        assert r['task']==e['task'] and r['ok']==e['ok'] and int(r['tokens'])==7*int(e['frames'])
        assert abs(float(r['score'])-float(r['token_mean'])*int(r['tokens']))<1e-10
        assert 0<float(r['fisher'])<math.inf
    layouts=[];sensitivity=[];stats=read(folder/'stats.csv')
    assert len(stats)==50
    for a in ('w2','d2','d4','ws','ds'):
        for sel in ('1','0'):
            subset=[r for r in data if r['arm']==a and r['selected']==sel]
            assert len(subset)==len(episodes) and {key(r) for r in subset}==set(episodes)
            for s in sorted({r['seed'] for r in subset}):
                group=[r for r in subset if r['seed']==s];assert len(group)==4
                parts=[[r for r in group if r['pair']==i] for i in ('0','1')]
                assert all(len(p)==2 and p[0]['fold']==p[1]['fold'] for p in parts)
                pooled=len({r['fold'] for r in group})==1;assert pooled==(a[0]=='d')
                val=avg([cov(p) for p in parts])
                layouts.append(dict(arm=a,selected=sel,task=group[0]['task'],seed=s,paired=val,
                                    all_pairs=cov(group) if pooled else '',fisher=avg([float(r['fisher']) for r in group])))
            for k in ['-1','0','1','2','3']:
                group=[r for r in layouts if r['arm']==a and r['selected']==sel and (k=='-1' or r['task']==k)]
                summary,=[r for r in stats if r['arm']==a and r['selected']==sel and r['task']==k]
                for metric in ['paired']+(['all_pairs'] if a[0]=='d' else []):
                    def estimate(rows):return avg([r[metric] for r in rows])/math.sqrt(avg([r['fisher'] for r in rows]))
                    point=estimate(group)
                    if metric=='paired':assert abs(point-float(summary['normalized']))<1e-10
                    leave=[estimate([r for r in group if r['seed']!=q['seed']]) for q in group]
                    sensitivity.append(dict(arm=a,selected=sel,task=k,metric=metric,normalized=point,
                                            drop_min=min(leave),drop_max=max(leave),positive_layouts=sum(r[metric]>0 for r in group),
                                            negative_layouts=sum(r[metric]<0 for r in group),total=len(group)))
                    if k=='-1' and sel=='0':print(a,metric,round(point,4),round(min(leave),4),round(max(leave),4))
    for name,rows in [('layout',layouts),('sensitivity',sensitivity)]:
        path=folder/(name+'.csv')
        if path.exists():assert read(path)==[{k:str(v) for k,v in r.items()} for r in rows]
        else:save(path,rows)
        print(name,len(rows),sha(path))


if __name__=='__main__':
    assert sys.argv[1:] in (['rehearsal'],['new']);check(sys.argv[1])
