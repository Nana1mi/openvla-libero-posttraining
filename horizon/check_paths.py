"""Deterministic two-context decoder for prefix generation tests; no model imports."""
from types import SimpleNamespace
import torch
import numpy as np
from prefix_paths import examples,generate,validate
from verify import read,sha
from pathlib import Path

class Toy:
    def __init__(self):self.lm=SimpleNamespace(model=self,lm_head=self.head)
    def pixels(self,rgb):return torch.from_numpy(rgb[:,0,0,:1].copy()).float()
    def prompt(self,x):return 7 if 'next' in x else 1
    def embed(self,pix,t):return (pix+t)[:,None]
    def embed_tokens(self,ids):return (ids-31744).float()[...,None]
    def __call__(self,inputs_embeds,past_key_values,**kwargs):
        z=inputs_embeds if past_key_values is None else (past_key_values*3+inputs_embeds)%256
        return SimpleNamespace(past_key_values=z,last_hidden_state=z)
    def head(self,h):return -(torch.arange(32000)-31744-h).abs().float()

def check():
    assert sha(Path('horizon/curve/weights.csv'))=='26757c7c61ab2b4ff79add9995754bc9387d4be3c205503fd4ab5f22cefc45c0'
    rows=read(Path('horizon/curve/selection.csv'));n=0
    for seed,k,j,task,prompt,d in examples():
        r=rows.pop(0);assert [int(r[key]) for key in ('seed','task','rep','frames')]==[seed,k,j,len(d['ids'])]
        n+=len(d['ids'])
    assert n==152 and not rows
    rgb,ids,u=(d[key][:5] for key in ('rgb','ids','u'))
    pi=Toy();data=generate(pi,task,prompt,rgb,ids,u)
    ref={key:a[0].copy() for key,a in data.items()};ref['u']=u
    assert validate(data,ref)['disagreement']>.5
    for t in range(7):
        alt=ids.copy();alt[:,t:]=31744+31999-alt[:,t:].astype(np.int64)
        noise=u.copy();noise[:,t:]=1-noise[:,t:];b=generate(pi,task,prompt,rgb,alt,noise)
        for key in ('z','pos','h'):
            np.testing.assert_array_equal(data[key][:,:,:t+1],b[key][:,:,:t+1])
    for key in ('ids','z','pos','h'):
        broken={name:a.copy() for name,a in data.items()}
        if key=='ids':broken[key][1,0,0]=31744+(int(data[key][1,0,0])-31744+128)%256
        else:broken[key][2,0,0,0]+=1
        try:validate(broken,ref)
        except AssertionError:continue
        raise AssertionError('undetected mutation '+key)
    print('verified 152 logged frames, prompt and image routing; toy causal decoding, paired CDF and corruption rejection')

if __name__=='__main__':check()
