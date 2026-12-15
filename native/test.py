from pilot import Native,OffScreenRenderEnv,reset,file,frame,image,time,np,Path,hashlib,torch
from audit import write
root=Path('native');out=root/'test';out.mkdir(exist_ok=True)
arms=['base','grpo','route','em']
def evaluate(pi,envs,seeds,weights):
    obs=[];tags=[];us=[];rows=[];rec=[];t=time.monotonic()
    for j,seed in enumerate(seeds):
        hashes=set()
        for k,arm in enumerate(arms):
            e=envs[len(obs)];o=reset(e,seed);obs.append(o);tags.append(k);rec.append([])
            h=hashlib.sha256(e.get_sim_state().tobytes()+image(o).tobytes()).hexdigest();hashes.add(h)
            rows.append(dict(seed=seed,arm=arm,initial=h));us.append(np.random.default_rng(100*seed).random((520,7)))
        assert len(hashes)==1
    us=np.stack(us);live=list(range(len(obs)));tags=np.asarray(tags)
    for step in range(520):
        pics=[image(obs[i]) for i in live];acts,ids,stats,logits,_=pi.act(pics,us[live,step],delta=weights[tags[live].tolist()]);again=[]
        for j,i in enumerate(live):
            e=envs[i];s=e.get_sim_state().copy();obs[i],r,_,_=e.step(acts[j].tolist());ok=int(e.check_success());assert ok==int(r>0)
            rec[i].append((s,acts[j],ids[j],stats[j],logits[j],r,frame(e),pics[j]))
            if ok or step==519:
                data={k:np.stack(v) for k,v in zip('states actions ids stats logits reward post rgb'.split(),zip(*rec[i]))}
                f=out/f"{rows[i]['arm']}_{rows[i]['seed']}.npz"
                np.savez(f,**data,u=us[i,:step+1],ok=ok);st=data['stats'][:,:,1]
                rows[i].update(ok=ok,n=step+1,goals=int(frame(e)[-2:].sum()),H=st.mean(),H150=st[:150].mean(),grip=st[:,6].mean(),sha256=hashlib.sha256(f.read_bytes()).hexdigest());rec[i]=None
            else:again.append(i)
        live=again
        if step%80==0:print('test',seeds,step,len(live),round(time.monotonic()-t,2))
        if not live:break
    print('results',seeds,[r['ok'] for r in rows]);return rows
if __name__=='__main__':
    pi=Native();envs=[];rows=[]
    weights=torch.stack([torch.zeros(256,4096)]+[torch.load(root/'ck'/f'{arm}_10.pt',weights_only=True) for arm in arms[1:]]).cuda()
    try:
        for _ in range(12):envs.append(OffScreenRenderEnv(bddl_file_name=str(file),camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True))
        for i in [84100,84103]:
            rows.extend(evaluate(pi,envs,[i,i+1,i+2],weights));write('test.csv',rows)
    finally:
        for e in envs:e.close()
