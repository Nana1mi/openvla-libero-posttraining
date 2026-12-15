"""After panel verification only: can a fixed soup-first prompt reproduce all routed targets?"""
from pathlib import Path
from collections import Counter
import hashlib
import sys, os
import numpy as np
import oneshot_check as c

def order(post):
    assert post[-1].all()
    # Earliest step of the final uninterrupted streak ending in success, one per predicate.
    def last(j):
        return next((i+1 for i in range(len(post)-1,-1,-1) if not post[i,j]),0)
    a,b=last(0),last(1)
    return int(a>b),int(a==b)

def audit(k):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    prefix='round'+str(k)+'_'
    if not all((c.d/(prefix+s+'.csv')).is_file() for s in ['summary','pairs','interaction','cold','signals']):
        raise SystemExit('Panel incomplete')
    c.plan();c.init();c.panel(k)
    rows=[];out=[]
    for arm in 'DFG':
        label=arm+str(k)
        ln=c.one(label+'/lineage')
        g=c.rows(ln['pool']+'/checked')
        routes=c.rows(label+'/routes')
        teachers={r['student']:r for r in c.rows(label+'/teachers')} if int(ln['teacher_frames']) else {}
        index={};hist={};ids=set()
        for i,(r,t) in enumerate(zip(g,routes)):
            f=Path(r['file'])
            assert f.parent.parent.name==ln['pool'] and c.sha(f)==r['sha256']==t['student']
            with np.load(f,allow_pickle=False) as z:
                assert z['pre'].shape==z['post'].shape==(int(r['n']),2)
                assert np.array_equal(z['pre'][1:],z['post'][:-1])
                if int(r['ok']):
                    hist[r['sha256']]=order(z['post'])
                else:
                    index[r['sha256']]=(z['pre'].copy(),hashlib.sha256(z['ids'][:,:6].tobytes()).hexdigest())
        for j in range(0,32,8):
            wins=[r['sha256'] for r in g[j:j+8] if int(r['ok'])]
            counts=Counter(hist[w] for w in wins)
            failures=frames=changed=alt=0
            for t in routes[j:j+8]:
                if t['sdpo']!='1':continue
                src=t['student'];w=t['teacher'];assert w==wins[0]
                first,tie=hist[w];assert (first,tie)==(int(t['first']),int(t['tie']))
                ids.add(w)
                pre,idx=index[src]
                v=teachers.pop(src);assert v['prefix']==idx and v['teacher']==w
                # Fixed order starts with soup and asks for sauce only when soup is already in.
                static=pre[:,0].astype(int)
                chosen=static if not first else 1-pre[:,1].astype(int)
                assert int(v['sauce'])==int(chosen.sum()) and int(v['soup'])==len(pre)-int(chosen.sum())
                changed+=int((static!=chosen).sum())
                if any(hist[x][0]!=first for x in wins):alt+=int((static!=(1-pre[:,1])).sum())
                failures+=1;frames+=len(pre)
            rows.append(dict(label=label,seed=g[j]['seed'],soup_first=counts[0,0],sauce_first=counts[1,0],tie=counts[0,1],
                distill=failures,frames=frames,different_vs_fixed=changed,any_other_peer_changes=alt))
        assert not teachers
        total={k:sum(x[k] for x in rows[-4:]) for k in list(rows[-1])[2:]}
        assert total['frames']==int(ln['teacher_frames'])
        out.append(dict(label=label,used_peers=len(ids),**total))
    c.fixed(prefix+'order',rows)
    c.fixed(prefix+'order_summary',out)
    for r in out:print(r)

if __name__=='__main__':
    assert sys.argv[1:] in (['1'],['2'])
    audit(int(sys.argv[1]))
