"""Restore rollout batch slots and token prefixes before capturing last-block inputs."""
import os,sys
from pathlib import Path
import numpy as np
from expand import check, tasks
from verify import read, save, sha

root=Path('horizon/block31')


def table(pool):
    index=Path('horizon')/pool/'episodes.csv'; rows=read(index)
    if pool=='expand':
        assert sha(index)=='c16b1d7b5bbc901da54eb67d0e230ebfcdb7afa4b2eec3cc0eb57d631e403794'
        start,count=97100,4
    else:
        assert pool=='breadth' and len(read(index.parent/'audit.csv'))==16
        assert sha(index.parent/'design.csv')=='83a988bd7c8203afc4f3d61f67d210824c00898fb47c65b4babd0dd593714ad7'
        start,count=106100,8
    expected=[(k,start+100*k+i,j) for k in range(4) for i in range(count) for j in range(4)]
    assert [tuple(int(r[t]) for t in ('task','seed','rep')) for r in rows]==expected
    return rows


def batches(rows):
    assert len(rows)%16==0
    for offset in range(0,len(rows),16):
        part=rows[offset:offset+16];slots=[];k=int(part[0]['task'])
        for i,r in enumerate(part):
            s,j=int(r['seed']),int(r['rep']);p=Path(r['file'])
            assert int(r['task'])==k and i%4==j and sha(p)==r['sha256']
            assert r=={a:str(b) for a,b in check(p,k,s,j).items()}
            with np.load(p,allow_pickle=False) as x:
                ix=x['idx'];slots.append(dict(idx=ix,rgb=x['rgb'],ids=x['ids'][ix],u=x['u'][ix],
                                              h=x['hidden'],z=x['logits'][ix]))
        for t in range(max(len(a['idx']) for a in slots)):
            active=[i for i,a in enumerate(slots) if t<len(a['idx'])]
            assert active and all(slots[i]['idx'][t]==8*t for i in active)
            # Keep the batch shape constant. Padded images are never training data.
            padded=[i if i in active else active[0] for i in range(16)]
            batch={name:np.stack([slots[i][name][t] for i in padded]) for name in ('rgb','ids','u','h','z')}
            batch.update(task=k,step=8*t,offset=offset,live=np.asarray(active,dtype=int))
            yield batch


def validate(pool):
    rows=table(pool); seen=set(); results=[]; total=0
    for i,b in enumerate(batches(rows)):
        assert b['h'].shape==(16,7,4096) and b['z'].shape==(16,7,256)
        assert b['rgb'].shape==(16,224,224,3) and b['ids'].shape==b['u'].shape==(16,7)
        for slot in b['live']:
            traj=b['offset']+slot; row=rows[traj];key=(traj,b['step'])
            assert key not in seen;seen.add(key)
            seeds=100*int(row['seed'])+int(row['rep'])
            np.testing.assert_array_equal(b['u'][slot],np.random.default_rng(seeds).random((520,7))[b['step']])
        total+=len(b['live'])
        results.append(dict(batch=i,task=b['task'],offset=b['offset'],step=b['step'],active=len(b['live']),
                            live_mask=sum(1<<int(s) for s in b['live'])))
    assert seen=={(i,t) for i,r in enumerate(rows) for t in range(0,int(r['n']),8)}
    assert total==sum(int(r['frames']) for r in rows)
    dest=root/(pool+'_slots.csv');root.mkdir(exist_ok=True)
    if dest.exists():assert read(dest)==[{k:str(v) for k,v in r.items()} for r in results]
    else:save(dest,results)
    print('verified slots',pool,len(results),total,16*len(results)-total,sha(dest))


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    assert sys.argv[1:] in (['expand'],['breadth'])
    validate(sys.argv[1])
