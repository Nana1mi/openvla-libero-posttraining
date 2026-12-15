"""Checkpoint-only geometry. Does not read held trajectories or alter any model."""
from pathlib import Path
from verify import read,sha,save
import itertools,os,math
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
import torch
import numpy as np
root=Path('horizon/delay')
def fixed(name,rows):
    f=root/(name+'.csv')
    if not f.exists():save(f,rows)
    assert read(f)==[{k:str(v) for k,v in r.items()} for r in rows]
def dot(a,b):
    # trace(Aa.T Ba.T Bb Ab) = sum((Ba.T Bb) * (Aa Ab.T))
    A,B=a;C,D=b
    return float(((B.T@D)*(A@C.T)).sum())
def main():
    fits=read(root/'fits.csv');assert len(fits)==4
    layers=[];blocks={};scales={}
    for r in fits:
        name=r['arm'];f=root/(name+'.pt');assert sha(f)==r['sha256']
        v=torch.load(f,map_location='cpu',weights_only=True)
        assert len(v)==16
        p=[a.detach().numpy().astype(np.float64) for a in v]
        w=list(zip(p[::2],p[1::2]));blocks[name]=w;scales[name]=s=float(r['scale'])
        total=sum(dot(b,b) for b in w)
        norm=math.sqrt(total)
        assert math.isclose(norm*s,float(r['effective_matrix_norm']),rel_tol=1e-3)
        for i,b in enumerate(w):
            assert b[0].shape==(2,4096) and b[1].shape==(4096,2)
            power=dot(b,b)
            layers.append(dict(arm=name,layer=i//2+28,proj='qv'[i%2],power_share=power/total,raw_block=math.sqrt(power),raw_total=norm,scaled_total=norm*s))
    fixed('geometry',layers)
    rows=[]
    for a,b in itertools.combinations(blocks,2):
        for group in ['all','q','v']:
            ix=[i for i in range(8) if group=='all' or 'qv'[i%2]==group]
            def cross(x,y):return sum(dot(blocks[x][i],blocks[y][i]) for i in ix)
            x=cross(a,a);y=cross(b,b);z=cross(a,b)
            c=z/math.sqrt(x*y);assert abs(c)<=1.00000001
            rows.append(dict(a=a,b=b,group=group,cosine=c,raw_ratio=math.sqrt(y/x),scaled_ratio=math.sqrt(y/x)*scales[b]/scales[a]))
    fixed('geometry_pairs',rows)
    print('checked',len(layers),len(rows))
    for r in rows:
        if r['group']=='all':print(r)
if __name__=='__main__':main()
