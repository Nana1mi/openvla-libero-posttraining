"""Kitchen-only endpoint audit. Keep the rollout manifest's generic first field intact."""
import os,sys
from pathlib import Path
from itertools import product
import numpy as np
from verify import read,sha,save

root=Path('horizon')
names=('base','sft','grpo','phase','placement_only_change','closure_only_change')
categories=('never_in','outside_at_end','inside_open','ok')


def classify(k,pre,post):
    assert k in (0,1) and pre.shape==post.shape==(len(pre),2) and len(pre)>0
    assert np.isin(pre,[0,1]).all() and np.isin(post,[0,1]).all()
    np.testing.assert_array_equal(pre[1:],post[:-1])
    assert not pre.all(1).any()
    # BDDL columns: drawer (closed, inside); microwave (inside, closed).
    states=np.concatenate((pre[:1],post)).astype(int)
    inside=states[:,1-k];closed=states[:,k]
    def first(mask):return next((i for i,v in enumerate(mask,1) if v),-1)
    any_goal=first(post.any(1));occupied=first(inside[1:])
    entered=first(np.diff(inside)==1);miss=first((np.diff(closed)==1)&(inside[1:]==0))
    reached=int(inside.any());end=int(inside[-1]);ok=int(inside[-1]*closed[-1])
    y=[1-reached,reached-end,end-ok,ok]
    assert sum(y)==1 and min(y)==0
    return dict(first_any=any_goal,first_occupied=occupied,first_insert=entered,
                start_in=int(inside[0]),first_empty_close=miss,empty_event=int(miss>0),
                any_differs=int(any_goal!=occupied),reached=reached,
                lost_once=int((np.diff(inside)<0).any()),**dict(zip(categories,y)))


def test():
    for k in (0,1):
        def trace(seq):
            states=np.array([[v//2,v%2] for v in seq]);states=states if k==0 else states[:,::-1]
            return classify(k,states[:-1],states[1:])
        assert trace([0,2])['never_in']==1 and trace([0,2])['any_differs']==1
        assert trace([0,1,0])['outside_at_end']==1 and trace([0,1,1])['inside_open']==1
        assert trace([0,1,0,1,3])['ok']==1 and trace([0,3])['first_insert']==1
        assert trace([1,1,3])['first_insert']==-1 and trace([1,1,3])['start_in']==1
        assert trace([2,2,0,1,3])['empty_event']==0
        for seq in ([3,0],[0,3,0],[0,4]):
            try:trace(seq)
            except AssertionError:continue
            raise AssertionError('invalid endpoint accepted')


def frozen(path,items):
    if path.exists():assert read(path)==[{k:str(v) for k,v in r.items()} for r in items]
    else:save(path,items)
    print(path,len(items),sha(path))


def check_train():
    files=[root/'event_sampling/32/episodes.csv',root/'stage_controls/32/signals.csv',root/'kitchen_events/32/events.csv']
    for p,h in zip(files,('1a65e0e0ed3c6933ee9ebf43f7febd11a75972def018183d24cfe5401d83afa9',
                         '52d8d6e7ea566ef3d4c106b39c4daef2f5ccec155f49a4b04f97fbca530e5896',
                         '1eafc0ffbb88fc9649e9e2ede09511052b264d3d9baa43c41fee8bb6a93a6481')):assert sha(p)==h
    records=[]
    for r,s,event in zip(*map(read,files)):
        assert all(r[key]==s[key]==event[key] for key in ('seed','rep','task','ok'))
        p=Path(r['file']);assert sha(p)==r['sha256']==event['sha256']
        with np.load(p,allow_pickle=False) as x:
            row=classify(int(r['task']),x['pre'],x['post']);steps=x['idx']
            assert row['ok']==int(x['reward'][-1]>0)==int(r['ok'])
            assert int(r['first'])==int(s['first'])==row['first_occupied']==row['first_insert']
            after=(steps>=int(s['first']))&(int(s['first'])>0)
            assert int(after.sum())==int(s['late']) and int((~after).sum())==int(s['early'])
            assert row['empty_event']==int(event['empty_event']) and row['lost_once']==int(event['lost_in'])
            records.append(dict(task=int(r['task']),seed=r['seed'],rep=r['rep'],**row))
    assert len(records)==32
    return records


def check_panel(records):
    folder=root/'stage_eval';src=folder/'episodes.csv';stamp=sha(src);rows=read(src)
    assert len(rows) in (24,48,72,96)
    seeds=[104100+100*k+i for k in (0,1) for i in range(8)][:len(rows)//6]
    assert [(int(r['seed']),r['arm']) for r in rows]==list(product(seeds,names))
    refs=read(folder/f'events_{len(rows)}.csv');assert len(refs)==len(rows)
    seen={r['initial'] for r in read(root/'expand/episodes.csv')}
    assert not seen.intersection(r['initial'] for r in rows)
    for field in ('layout','initial'):
        assert len({r[field] for r in rows})==len(seeds)
        assert all(len({r[field] for r in rows if int(r['seed'])==s})==1 for s in seeds)
    table=[]
    for r,q in zip(rows,refs):
        k=int(r['task']);s=int(r['seed']);a=r['arm']
        assert k==(s-104100)//100 and all(q[key]==r[key] for key in ('seed','task','arm','ok'))
        p=folder/'test'/f'{s}_{a}.npz';assert sha(p)==r['sha256']
        with np.load(p,allow_pickle=False) as x:
            assert int(r['n'])==len(x['post']) and str(x['initial'])==r['initial']
            result=classify(k,x['pre'][:,-2:],x['post'][:,-2:])
            assert result['ok']==int(r['ok'])==int(x['reward'][-1]>0)
            assert result['first_any']==int(r['first']) and result['lost_once']==int(q['lost_in'])
            for key in ('start_in','first_insert','empty_event'):assert result[key]==int(q[key])
            table.append(dict(task=k,seed=s,arm=a,**result,sha256=r['sha256']))
    assert sha(src)==stamp
    return table


def summarize(table):
    results=[];pairs=[]
    for k in (-1,0,1):
        group=[r for r in table if k<0 or r['task']==k]
        if not group:continue
        arms=names if 'arm' in table[0] else ('train',)
        counts={}
        for a in arms:
            sub=[r for r in group if r.get('arm','train')==a]
            v={key:sum(r[key] for r in sub) for key in (*categories,'any_differs','start_in','empty_event','lost_once','reached')}
            assert sum(v[key] for key in categories)==len(sub)
            counts[a]=v;results.append(dict(task=k,arm=a,n=len(sub),**v))
        if 'arm' not in table[0]:continue
        for b in ('grpo','sft','base','placement_only_change','closure_only_change'):
            delta={key:counts['phase'][key]-counts[b][key] for key in categories}
            y={(r['seed'],r['arm']):r['ok'] for r in group}
            diffs=[y[s,'phase']-y[s,b] for s in sorted({r['seed'] for r in group})]
            assert sum(delta.values())==0 and sum(diffs)==delta['ok']
            discord=diffs.count(1)+diffs.count(-1)
            p=sum(abs(sum(signs))>=abs(sum(diffs)) for signs in product((-1,1),repeat=discord))/2**discord
            pairs.append(dict(task=k,arm='phase',reference=b,n=len(diffs),wins=diffs.count(1),losses=diffs.count(-1),
                              ties=diffs.count(0),delta=sum(diffs)/len(diffs),p_exact=p,**delta))
    return results,pairs


def main(training):
    test();records=check_train()
    if not training:records=check_panel(records)
    summary,pairs=summarize(records)
    if training:
        synthetic=[dict(r,arm=a) for r in records if r['rep']=='0' for a in names]
        ties=summarize(synthetic)[1];assert len(ties)==15 and all(p['p_exact']==1 and p['ok']==0 for p in ties)
        print(summary)
    elif len(records)==96:
        official=read(root/'stage_eval/pairs.csv')
        for r in pairs:
            group={-1:'all',0:'drawer',1:'microwave'}[r['task']]
            q,=[q for q in official if (q['group'],q['arm'],q['reference'])==(group,'phase',r['reference'])]
            for key in ('wins','losses','ties','n','delta','p_exact'):assert float(q[key])==r[key]
    dest=root/'stage_outcomes'/('train' if training else str(len(records)));dest.mkdir(parents=True,exist_ok=True)
    for name,items in [('episodes',records),('summary',summary),('pairs',pairs)]:
        if items:frozen(dest/(name+'.csv'),items)


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and sys.argv[1:] in (['--check'],['--audit'])
    main(sys.argv[1]=='--check')
