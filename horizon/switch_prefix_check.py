"""Check completed blocks only. Never write to the main queue's audit tables."""
from pathlib import Path
import numpy as np
from verify import read,save,sha,transfer

root=Path('horizon/transfer')

def run():
    rows=read(root/'episodes.csv');seeds=sorted({int(r['seed']) for r in rows})
    assert seeds==[96100+100*k+j for k in range(3) for j in range(6)][:len(seeds)]
    assert len(rows)%21==0 and len(rows)==7*len(seeds)>0
    checks=[]
    for s in seeds:
        batch={r['arm']:r for r in rows if int(r['seed'])==s};assert list(batch)==transfer
        paths={a:root/'test'/f'{s}_{a}.npz' for a in batch}
        for a,r in batch.items():
            assert sha(paths[a])==r['sha256']
            with np.load(paths[a]) as x:
                found=np.flatnonzero(x['post'][:,-2:].sum(1)>=1);n=len(x['ids'])
                t=int(found[0]+1) if len(found) else -1
                assert t==int(r['first']) and n==int(r['n'])
                seen=int(r['trigger_seen_at_next_call'])
                assert seen==t or (t==n and seen==-1)
        for a in ('opsd','sft'):
            for left,right in [('base','late_'+a),(a,'early_'+a)]:
                t=int(batch[left]['first']);assert t==int(batch[right]['first'])
                stop=520 if t<0 else t
                with np.load(paths[left]) as x,np.load(paths[right]) as y:
                    for key in ('states','imagesha','pre','post','reward','ids','actions','contact','u','logits'):
                        np.testing.assert_array_equal(x[key][:stop],y[key][:stop])
                    if stop<min(len(x['ids']),len(y['ids'])):
                        for key in ('states','imagesha','pre','u'):np.testing.assert_array_equal(x[key][stop],y[key][stop])
                checks.append(dict(seed=s,left=left,right=right,first=t,steps=stop,
                                   left_ok=int(batch[left]['ok']),right_ok=int(batch[right]['ok'])))
    save(root/f'prefix_{len(rows)}.csv',checks)
    print(len(rows),'episodes',len(checks),'pairs',sum(c['steps'] for c in checks),'paired pre-switch steps verified')

if __name__=='__main__':run()
