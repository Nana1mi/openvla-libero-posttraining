"""Secondary paired rollout analysis. No interim efficacy reads."""
import os,sys,statistics
import numpy as np
from pathlib import Path
from original_pool import read,fixed,sha
root=Path('horizon/original_eval')
out=Path('horizon/original_evidence')
others=['base','sft','grpo','sdpo','route']
def first(x):
    ids=np.flatnonzero(x)
    return int(ids[0]) if len(ids) else -1
def split(x,y):
    n=min(len(x['ids']),len(y['ids']))
    assert n>0 and np.array_equal(x['u'][:n],y['u'][:n])
    ids=x['ids'][:n]!=y['ids'][:n];diff=x['actions'][:n]!=y['actions'][:n]
    assert not (diff&~ids).any()
    ti=first(ids.any(1));t=first(diff.any(1))
    end=n if t<0 else t+1
    state=first((x['states'][:end]!=y['states'][:end]).reshape(end,-1).any(1))
    image=first(x['imagesha'][:end]!=y['imagesha'][:end])
    match=(state<0 and image<0)
    if t<0 and match:
        assert len(x['ids'])==len(y['ids'])
        assert np.array_equal(x['post'],y['post'])
    col=first(diff[t]) if t>=0 else -1
    return dict(shared_n=n,token_t=ti,action_t=t,axis=col,hidden_by_decode=int(ti!=-1 and (t==-1 or ti<t)),
                prefix_equal=int(t>=0 and not ids[t,:col].any()),state_mismatch_t=state,image_mismatch_t=image,
                same_before=int(match),prior=int(y['pre'][t].sum()) if t>=0 and match else -1)
def tests():
    x=dict(ids=np.ones((3,7),dtype=int),actions=np.zeros((3,7)),pre=np.zeros((3,2)),post=np.zeros((3,2)),
           u=np.zeros((3,7)),states=np.zeros((3,11)),imagesha=np.arange(3))
    y={k:v.copy() for k,v in x.items()}
    assert split(x,y)['action_t']==-1
    y['ids'][0,6]=2
    assert split(x,y)['hidden_by_decode']==1
    y['ids'][1,3]=3;y['actions'][1,3]=.005;y['states'][2,1]=.1
    a=split(x,y);assert a['action_t']==1 and a['axis']==3 and a['same_before']==1
    y['imagesha'][1]=55
    assert split(x,y)['same_before']==0
    print('verified synthetic cases')
def run():
    rows=read(root/'episodes.csv');checks=read(root/'checked_192.csv');sums=read(root/'pairs.csv')
    assert len(rows)==len(checks)==192 and len(sums)==75
    for n in (24,144):
        assert rows[:n]==read(root/f'episodes_{n}.csv')
        assert checks[:n]==read(root/f'checked_{n}.csv')
    files=[Path('horizon/original_divergence.py'),Path('horizon/original_divergence.md')]+[root/k for k in ('episodes.csv','checked_192.csv','pairs.csv','source.csv')]
    fixed(out/'divergence_sources.csv',[dict(path=str(p),sha256=sha(p)) for p in files])
    results=[]
    for i in range(0,192,6):
        group=rows[i:i+6];assert [a['arm'] for a in group]==others+['srpo']
        assert len({(r['seed'],r['initial'],r['noise'],r['task']) for r in group})==1
        def load(r):
            f=root/'raw'/(r['seed']+'_'+r['arm']+'.npz')
            assert sha(f)==r['sha256']
            with np.load(f,allow_pickle=False) as z:
                return {k:z[k] for k in ('u','ids','actions','imagesha','states','pre','post')}
        f=group[-1];y=load(f)
        for r in group[:-1]:
            x=load(r);a=split(x,y)
            results.append(dict(seed=r['seed'],task=r['task'],contrast='srpo-'+r['arm'],**a,
                delta=int(f['ok'])-int(r['ok']),F=int(f['ok']),other=int(r['ok'])))
    summary=[]
    for r in sums:
        if not r['contrast'].startswith('srpo-'):continue
        subset=[v for v in results if v['contrast']==r['contrast'] and r['group'] in ('all',v['task'])]
        assert len(subset)==int(r['n'])
        wins=sum(v['delta']==1 for v in subset);losses=sum(v['delta']==-1 for v in subset)
        assert (wins,losses)==(int(r['wins']),int(r['losses']))
        d=[v for v in subset if v['action_t']>=0 and v['same_before']]
        bad=sum(1-v['same_before'] for v in subset)
        summary.append(dict(group=r['group'],contrast=r['contrast'],n=len(subset),first_token_diff=sum(v['token_t']>=0 for v in subset),
            pre_mismatch=bad,action_diff_clean=len(d),identical_clean=len(subset)-bad-len(d),
            prior_positive=sum(v['prior']>0 for v in d),grip_first=sum(v['axis']==6 for v in d),
            median_t_if_different=statistics.median(v['action_t'] for v in d) if d else 'NA',
            wins=wins,losses=losses,discordant_clean=sum(abs(v['delta']) for v in d)))
    assert len(results)==160 and len(summary)==25
    fixed(out/'divergence_rows.csv',results);fixed(out/'divergence.csv',summary)
    print('verified endpoint pairs',len(results),len(summary),'prefix discrepancies',sum(1-r['same_before'] for r in results))
if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    tests()
    if sys.argv[1:]==['--complete']:run()
    else:assert sys.argv[1:]==['--test']
