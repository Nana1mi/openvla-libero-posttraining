import os,time,random,sys,json,hashlib
from pathlib import Path
from policy import Native,task,torch,np,image
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
out=Path('native/traces');out.mkdir(exist_ok=True)
file=Path(get_libero_path('bddl_files'))/'libero_10'/('LIVING_ROOM_SCENE2_'+task.replace(' ','_')+'.bddl')
assert torch.cuda.device_count()==1 and '4090' in torch.cuda.get_device_name(0)
def reset(e,seed):
    random.seed(seed);np.random.seed(seed);e.seed(seed);e.reset()
    for _ in range(10):o,*_=e.step([0]*6+[-1])
    return o
def frame(e):
    d=e.env;gs=d.parsed_problem['goal_state'];sim=d.sim.data
    return np.r_[sim.site_xpos[d.robots[0].eef_site_id],*[sim.body_xpos[d.obj_body_id[g[1]]] for g in gs],*[float(d._eval_predicate(g)) for g in gs]]
def group(pi,envs,seed,arm='base',cap=520):
    t=time.monotonic();obs=[reset(e,seed) for e in envs];n=len(obs)
    assert len({hashlib.sha256(e.get_sim_state().tobytes()).hexdigest() for e in envs})==1
    assert all(np.array_equal(o['agentview_image'],obs[0]['agentview_image']) for o in obs)
    us=np.stack([np.random.default_rng(100*seed+i).random((cap,7)) for i in range(n)])
    records=[[] for i in range(n)];live=list(range(n));success=[0]*n
    for step in range(cap):
        pics=[image(obs[i]) for i in live];acts,ids,h,logits,z=pi.act(pics,us[live,step]);next_live=[]
        for j,i in enumerate(live):
            e=envs[i];s=e.get_sim_state().copy();f=frame(e);obs[i],rew,done,_=e.step(acts[j].tolist());success[i]=int(e.check_success())
            records[i].append((s,f,pics[j],ids[j],acts[j],h[j],logits[j],z[j],rew,frame(e)))
            if not success[i]:next_live.append(i)
        live=next_live
        if step%50==0:print('step',seed,step,'success',sum(success),'seconds',round(time.monotonic()-t,1))
        if not live:break
    for i,rec in enumerate(records):
        data={k:np.stack(v) for k,v in zip('states pre rgb ids actions stats logits hidden reward post'.split(),zip(*rec))}
        np.savez(out/f'{arm}_{seed}_{i}.npz',**data,success=success[i],u=us[i,:len(rec)])
    print('complete',arm,seed,success,[len(r) for r in records],time.monotonic()-t,torch.cuda.max_memory_allocated()/2**20)
def main():
    pi=Native();envs=[];mode=sys.argv[1]
    try:
        for i in range(1 if mode=='check' else int(sys.argv[2])):
            envs.append(OffScreenRenderEnv(bddl_file_name=str(file),camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True))
        o=reset(envs[0],83100);im=image(o);pi.act([im],np.zeros((1,7)),check=True)
        if mode=='check':return
        for seed in map(int,sys.argv[3:]):group(pi,envs,seed)
    finally:
        for e in envs:e.close()
if __name__=='__main__':main()
