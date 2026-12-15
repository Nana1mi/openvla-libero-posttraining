"""Compare switch contrasts, including sign in log-odds space near saturation."""
import os
from pathlib import Path
import torch
from grip_partition import root,read,sha,store,binary
from swap_fit import pool


def odds(z):
    u=binary(z.double().log_softmax(-1))
    return u[:,0]-u[:,1]


def compare(b,heads,ix,split):
    z=b['z'][ix,6].double();h=b['h'][ix,6].double()
    t0,t1=[odds(b[k][ix,6]) for k in ('pos','neg')]
    s0,s1=[odds(z+h@heads[k].T) for k in ('positive','other')]
    x=t0-t1;y=s0-s1;tp=t0.sigmoid()-t1.sigmoid();sp=s0.sigmoid()-s1.sigmoid()
    assert (tp*x>=-1e-13).all() and (sp*y>=-1e-13).all()
    out=[]
    for j in range(len(z)):
        out.append(dict(split=split,seed=int(b['seed'][ix][j]),rep=int(b['rep'][ix][j]),step=int(b['step'][ix][j]),
                        task=int(b['task'][ix][j]),teacher=float(tp[j]),student=float(sp[j]),
                        teacher_odds=float(x[j]),student_odds=float(y[j])))
    return out


def describe(rows):
    x,y,t,s=[torch.tensor([r[k] for r in rows],dtype=torch.float64) for k in ('teacher','student','teacher_odds','student_odds')]
    rep=torch.tensor([r['rep'] for r in rows]);w=1/torch.bincount(rep)[rep].double()/6
    assert abs(float(w.sum())-1)<1e-12 and rep.unique().numel()==6
    return dict(frames=len(rows),teacher_up=int((t>1e-8).sum()),teacher_down=int((t< -1e-8).sum()),
                student_up=int((s>1e-8).sum()),student_down=int((s< -1e-8).sum()),
                student_odds_min=float(s.min()),student_odds_max=float(s.max()),
                teacher_tv=float(w@x.abs()),student_tv=float(w@y.abs()),student_net=float(w@y),
                teacher_up_mass=float(w@x.clamp_min(0)),teacher_down_mass=float(w@(-x).clamp_min(0)),
                student_up_mass=float(w@y.clamp_min(0)),student_down_mass=float(w@(-y).clamp_min(0)),
                teacher_mass_aligned=float(w@(x.abs()*(s*t>0))),teacher_mass_negative_rule=float(w@(-x).clamp_min(0)))


@torch.no_grad()
def run():
    folder=Path('horizon/swap');full=folder/'weights.csv';cv=folder/'cv/weights.csv'
    assert sha(full)=='774fa9acbde79711648553880b2f30dec129572a475535386b9cf397a9c074a5'
    assert sha(cv)=='40cb721ce7654e55b79774c0c8226dad0bf1e8681415dfd99797349c11201965'
    def weight(r):
        p=Path(r['path']) if 'path' in r else cv.parent/(r['name']+'.pt')
        assert sha(p)==r['sha256'];return torch.load(p,map_location='cpu',weights_only=True).double()
    heads={r['arm']:weight(r) for r in read(full) if r['arm'] in ('positive','other')}
    data=[];layouts=[];summary=[]
    for i in (0,1):
        b,_=pool(i);seeds=sorted(b['seed'].unique().tolist());assert len(seeds)==8
        for seed in seeds:
            ix=b['seed']==seed
            for tag in (['fit','out'] if i==0 else ['probe']):
                weights=heads
                if tag=='out':
                    matched=[r for r in read(cv) if int(r['hold'])==seed]
                    assert len(matched)==2 and all(int(r['held_frames'])==int(ix.sum()) for r in matched)
                    weights={r['arm']:weight(r) for r in matched}
                rows=compare(b,weights,ix,tag);data.extend(rows)
                layouts.append(dict(split=tag,seed=seed,task=rows[0]['task'],**describe(rows)))
    for tag in ('fit','out','probe'):
        sub=[r for r in layouts if r['split']==tag];assert len(sub)==8
        result=dict(split=tag)
        for k in list(sub[0])[3:]:
            vs=[r[k] for r in sub]
            result[k]=min(vs) if k.endswith('min') else max(vs) if k.endswith('max') else sum(vs) if isinstance(vs[0],int) else sum(vs)/8
        if tag!='out':
            refs=read(root/'historical.csv')
            for name,a,b in [('student_tv','student_positive','student_other'),('teacher_tv','positive','other')]:
                value,=[r for r in refs if r['pool']==tag and r['target']==a and r['ref']==b]
                assert abs(result[name]-float(value['command_tv']))<1e-10
        assert abs(result['student_tv']-result['student_up_mass']-result['student_down_mass'])<1e-12
        summary.append(result);print(result)
    for key,rows in [('frames',data),('layouts',layouts),('summary',summary)]:store(root/'sign',key,rows)


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    run()
