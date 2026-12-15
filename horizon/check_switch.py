"""Standalone test; use a CPU-only fake environment to observe the selected heads."""
from types import SimpleNamespace
from unittest.mock import patch
import torch
import numpy as np

class Probe:
    def act(self,imgs,u,delta):return delta.flatten().tolist()

fake=SimpleNamespace(ev=SimpleNamespace(Native=Probe,frame=lambda e:e),torch=torch,
                     previous=None,sha=None,save=None,records=None)
with patch.dict('sys.modules',{'rep':fake,'evaluate':fake.ev}):
    from transfer import Switched

pi=Switched();envs=np.zeros((2,2));before=torch.tensor([0,1]).view(2,1,1)
after=1-before
def step():return pi.act([0,1],None,before)
pi.begin(envs,after)
assert step()==[0,1]
envs[0,0]=1
assert step()==[1,1] and pi.when==[1,-1]
envs[0,0]=0
assert step()==[1,1]
envs[1,1]=1
assert step()==[1,0] and pi.when==[1,3]
envs[:]=0;pi.begin(envs,after)
assert step()==[0,1] and pi.when==[-1,-1]
print('pass: asymmetric latch, no reversion, trigger step, batch reset')
