"""CPU audit: what would the chosen sibling add relative to task order and progress?
Use only the current policy's refreshed training episodes. Never read held outcomes.
"""
from online2_common import home,read,sha,fixed,arms,os,Path,np,sys
from original_teacher import history,mode
def main(counts):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and len(counts)==5
    result=[]
    for name,n in zip(arms,counts):
        if not n:continue
        assert n in (8,16,24,32)
        folder=home/name/'pool'
        eps=read(folder/('episodes.csv' if n==32 else f'episodes_{n}.csv'))
        checks=read(folder/f'checked_{n}.csv')
        assert len(eps)==len(checks)==n
        for k in range(n//8):
            g=eps[8*k:8*k+8];winners={};before=[]
            assert len({r['initial'] for r in g})==1
            for i,r in enumerate(g):
                assert int(r['task'])==k and int(r['rep'])==i
                p=Path(r['file']);assert sha(p)==r['sha256']
                with np.load(p,allow_pickle=False) as a:
                    pre=a['pre'];post=a['post']
                    assert np.array_equal(pre[1:],post[:-1])
                    assert int(post[-1].all())==int(r['ok']) and not pre.all(1).any()
                    before.append(pre)
                    if int(r['ok']):
                        # First instant of uninterrupted validity until the terminal state.
                        run=[int(v[::-1].cumprod().sum()) for v in post.T]
                        textfirst=int(k==0)
                        ord2=int(run[1-textfirst]>run[textfirst]);tie=int(run[0]==run[1])
                        assert (ord2,tie)==history(k,post)
                        winners[i]=(ord2,tie)
            cases=[i for i in range(8) if i not in winners and winners]
            sibling=min(winners) if winners else -1
            same_first=winners[sibling][0] if winners else -1
            progress=0;change=0;total=0;alternatives=0
            for i in cases:
                x=before[i]
                chosen=mode(k,same_first,x);plain=mode(k,0,x)
                total+=len(x);progress+=int(plain.sum())
                change+=int((chosen!=plain).sum())
                if len({v[0] for v in winners.values()})>1:
                    alternatives+=int((mode(k,1,x)!=plain).sum())
            result.append(dict(arm=name,task=k,seed=g[0]['seed'],success=len(winners),
                reversed_successes=sum(v[0] for v in winners.values()),ties=sum(v[1] for v in winners.values()),
                sibling_for_failure=sibling,chosen_reverse=same_first,failure_eligible=len(cases),
                failure_frames=total,progress_changes=progress,chosen_order_changes=change,alternative_order_variation=alternatives))
        a=[r for r in result if r['arm']==name]
        print(name,{x:sum(r[x] for r in a) for x in ('success','reversed_successes','ties','failure_frames','progress_changes','chosen_order_changes','alternative_order_variation')})
    fixed(home/f'privilege_{sum(counts)}.csv',result)
if __name__=='__main__':main(list(map(int,sys.argv[1:])))
