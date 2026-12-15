"""Check recorded environment commands independently of the policy implementation."""
import json,sys
import numpy as np
from pathlib import Path
from verify import read,save,sha,panels

def decode(ids,cfg):
    assert ids.shape[1]==7 and ids.min()>=31744 and ids.max()<32000
    centers=np.linspace(-1.,1.,256)
    midpoint=(centers[1:]+centers[:-1])/2
    normalized=midpoint[np.minimum(31999-ids,254)]
    alpha=(normalized+1)/2
    value=np.where(cfg['mask'],(1-alpha)*np.array(cfg['q01'])+alpha*np.array(cfg['q99']),normalized)
    value[:,6]=np.where(value[:,6]>.5,-1.,1.)
    return value

def main(job):
    cfg=json.loads(Path('native/model/config.json').read_text())['norm_stats']['libero_10']['action']
    folder=Path('horizon')/job;data=read(folder/'episodes.csv');rows=[]
    arms=panels[job][1]
    for seed in sorted({r['seed'] for r in data}):
        group=[r for r in data if r['seed']==seed];assert [r['arm'] for r in group]==arms
        for r in group:
            arm=r['arm'];p=folder/'test'/f'{seed}_{arm}.npz';assert sha(p)==r['sha256']
            with np.load(p) as x:
                cmd=x['actions'];ids=x['ids'];expected=decode(ids,cfg)
                err=abs(expected-cmd);assert np.isfinite(err).all() and float(err.max())<1e-8
                np.testing.assert_array_equal(x['pre'][1:],x['post'][:-1])
                assert np.isfinite(x['states']).all() and np.isfinite(x['stats']).all()
                state=x['states'];pictures=x['imagesha']
                if arm=='base':base_cmd,base_state,base_pic=cmd,state,pictures
                length=min(len(cmd),len(base_cmd))
                delta=np.flatnonzero((cmd[:length]!=base_cmd[:length]).any(1))
                stop=int(delta[0])+1 if len(delta) else length
                np.testing.assert_array_equal(base_state[:stop],state[:stop])
                np.testing.assert_array_equal(base_pic[:stop],pictures[:stop])
                if not len(delta):assert len(cmd)==len(base_cmd)
                rows.append(dict(seed=seed,arm=arm,n=len(cmd),first_command_change=stop if len(delta) else -1,
                                 pre_states_verified=stop,max_error=err.max(),gripper_mismatch=int((err[:,6]>0).sum())))
    print(job,len(rows),sum(r['n'] for r in rows),'actions',sum(r['pre_states_verified'] for r in rows),'states vs base',max(r['max_error'] for r in rows),'max decoding error')
    save(folder/('decode_partial.csv' if '--partial' in sys.argv else 'decode.csv'),rows)

if __name__=='__main__':main(sys.argv[1])
