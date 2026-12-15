from pilot import Native,OffScreenRenderEnv,reset,file,frame,image,time,np,Path,hashlib
from audit import write
from PIL import Image

root=Path('native/forks');root.mkdir(exist_ok=True)
demo=dict(np.load('demo0.npz'))
anchors=[120,125,140,160,311,365]
temps=[.7,1.,1.3]

def restore(e,t):
    reset(e,87000+t)
    o=e.set_init_state(demo['states'][t]);g=e.robots[0].gripper
    # The last >= 8 commands before each selected frame have the same sign.
    # Restore the gripper integrator using the demonstration command history.
    g.current_action=np.zeros(2)
    n=int(e.env.control_timestep/e.env.model_timestep)
    for a in demo['actions'][max(0,t-20):t,-1]:
        for _ in range(n):g.format_action(np.array([a]))
    s=e.get_sim_state();np.testing.assert_allclose(s,demo['states'][t],atol=1e-8,rtol=0)
    xyz=np.linalg.norm(frame(e)[:3]-demo['ee_pos'][t-1]);assert not e.check_success()
    small=np.asarray(Image.fromarray(o['agentview_image']).resize((128,128)),float)
    ref=demo['agentview_rgb'][t-1].astype(float);mae=float(abs(small-ref).mean())
    return o,xyz,mae,hashlib.sha256(s.tobytes()+o['agentview_image'].tobytes()+g.current_action.tobytes()).hexdigest()

def run(pi,envs,pair):
    ts=np.repeat(pair,6);T=np.tile(temps,4);obs=[];meta=[];us=[];cap=360
    for i,(e,t) in enumerate(zip(envs,ts)):
        t=int(t);rep=i//3%2;o,xyz,mae,digest=restore(e,t);obs.append(o)
        if i%6==0:print('anchor',t,'xyz_diff',xyz,'rgb_mae',mae,'features',frame(e),'grip',e.robots[0].gripper.current_action)
        assert xyz<.01 and mae<15,(t,xyz,mae)
        meta.append(dict(t=t,rep=rep,temp=T[i],xyz_diff=xyz,rgb_mae=mae,digest=digest))
        us.append(np.random.default_rng(880000+10*t+rep).random((cap,7)))
    for k in [0,6]:assert len({m['digest'] for m in meta[k:k+6]})==1
    us=np.stack(us);live=list(range(len(envs)));rec=[[] for _ in envs];start=time.monotonic()
    for step in range(cap):
        pics=[image(obs[i]) for i in live];acts,ids,stats,logits,_=pi.act(pics,us[live,step],temp=T if step==0 else None)
        if not step:
            for k in [0,6]:assert (logits[k:k+6,0]==logits[k,0]).all()
        again=[]
        for j,i in enumerate(live):
            e=envs[i];s=e.get_sim_state().copy();obs[i],r,_,_=e.step(acts[j].tolist());ok=int(e.check_success());assert ok==int(r>0)
            rec[i].append((s,acts[j],ids[j],stats[j],logits[j],r,frame(e)))
            if step==0:
                y=demo['actions'][ts[i]];d=acts[j]-y
                meta[i].update(H=stats[j,:,1].mean(),H1=stats[j,0,1],Hfull=stats[j,:,0].mean(),err6=np.abs(d[:6]).mean(),err3=np.abs(d[:3]).mean(),grip=int(acts[j,6]!=y[6]),next_xyz=np.linalg.norm(frame(e)[:3]-demo['ee_pos'][ts[i]]))
                np.save(root/f"{ts[i]}_{i%6}_image.npy",pics[j])
            if ok or step==cap-1:
                data={k:np.stack(v) for k,v in zip('states actions ids stats logits reward post'.split(),zip(*rec[i]))}
                np.savez(root/f'{ts[i]}_{i%6}.npz',**data,u=us[i,:step+1],temp=T[i],t=ts[i])
                meta[i].update(ok=ok,steps=step+1,goals=int(frame(e)[-2:].sum()))
            else:again.append(i)
        live=again
        if step%60==0:print('fork',pair,step,len(live),round(time.monotonic()-start,2))
        if not live:break
    print('results',pair,[m['ok'] for m in meta]);return meta

if __name__=='__main__':
    pi=Native();envs=[];rows=[]
    try:
        for _ in range(12):envs.append(OffScreenRenderEnv(bddl_file_name=str(file),camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True))
        print('goal order',envs[0].env.parsed_problem['goal_state'])
        import csv
        if Path('native/fork.csv').exists():
            rows=list(csv.DictReader(open('native/fork.csv')))
            assert len(rows)==12
            for i,row in enumerate(rows):
                t=int(row['t']);o,xyz,mae,digest=restore(envs[i],t);assert digest==row['digest']
                with np.load(root/f'{t}_{i%6}.npz') as z:
                    row.update(xyz_diff=xyz,rgb_mae=mae,next_xyz=np.linalg.norm(z['post'][0,:3]-demo['ee_pos'][t]))
            write('fork.csv',rows)
        for pair in [anchors[:2],anchors[2:4],anchors[4:]][len(rows)//12:]:
            rows.extend(run(pi,envs,pair));write('fork.csv',rows)
    finally:
        for e in envs:e.close()
