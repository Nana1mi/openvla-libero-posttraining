from pathlib import Path
import numpy as np
from verify import audit,read,save,compare

def main():
    root=Path('horizon/transfer');audit('transfer')
    rows=read(root/'episodes.csv');out=[];pairs=[]
    for seed in sorted({r['seed'] for r in rows}):
        batch={r['arm']:r for r in rows if r['seed']==seed}
        def trace(a):return np.load(root/'test'/f'{seed}_{a}.npz',allow_pickle=False)
        for a in ('opsd','sft'):
            late='late_'+a;early='early_'+a
            for ref,twin in [('base',late),(a,early)]:
                stop=int(batch[ref]['first']);assert stop==int(batch[twin]['first'])
                if stop<0:stop=520
                with trace(ref) as p,trace(twin) as q:
                    for key in ('ids','actions','pre','post','imagesha','states','reward','u'):
                        np.testing.assert_array_equal(p[key][:stop],q[key][:stop])
            y=lambda key:int(batch[key]['ok'])
            late_effect=y(late)-y('base');early_effect=y(a)-y(late)
            assert early_effect+late_effect==y(a)-y('base')
            out.append(dict(arm=a,seed=seed,task=int(batch[a]['task']),y00=y('base'),y01=y(late),y10=y(early),y11=y(a),late_effect=late_effect,early_effect=early_effect,net=y(a)-y('base'),reach=int(int(batch[a]['first'])>0)-int(int(batch['base']['first'])>0),interaction=y(a)-y(late)-y(early)+y('base')))
    for a in ('opsd','sft'):
        for key in ('late_effect','early_effect','net','reach'):
            groups=[[r[key] for r in out if r['arm']==a and r['task']==k] for k in range(3)]
            pairs.append(dict(arm=a,contrast=key,**compare(groups)))
    save(root/'effects.csv',out);save(root/'contrasts.csv',pairs)

if __name__=='__main__':main()
