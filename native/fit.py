from policy import Native,torch,np,lo,hi,Path,task,time
from audit import write
from PIL import Image

root=Path('native');ck=root/'ck';ck.mkdir(exist_ok=True)
prompts=[task,'put the alphabet soup in the basket','put the tomato sauce in the basket']
def tensor(x):return torch.as_tensor(x,device='cuda')

@torch.no_grad()
def predict(pi,images,ids,mode):
    p=pi.prompt(prompts[mode]);rows=[]
    for j in range(0,len(images),12):
        emb=pi.embed(pi.pixels(images[j:j+12]),p)
        prefix=pi.lm.model.embed_tokens(tensor(ids[j:j+12,:6]).long())
        out=pi.lm.model(inputs_embeds=torch.cat([emb,prefix],1),use_cache=False,return_dict=True)
        rows.append(pi.lm.lm_head(out.last_hidden_state[:,-7:])[:,:,lo:hi].float().cpu().numpy())
    return np.concatenate(rows)

def teacher_check(pi):
    d=np.load('demo0.npz');idx=np.arange(1,388,3);a=d['actions'][idx].copy()
    np.testing.assert_array_equal(d['states'][1:,1:8],d['joint_states'][:-1])
    images=[np.asarray(Image.fromarray(im[::-1,::-1]).resize((224,224),Image.Resampling.LANCZOS)) for im in d['agentview_rgb'][idx-1]]
    l=np.array(pi.stats['q01']);h=np.array(pi.stats['q99']);b=((a-l)/(h-l)).clip(0,1);b[:,6]=(1-a[:,6])/2
    ids=31999-(b*255).astype(int);ref=tensor(ids-lo).long()[...,None]
    score=torch.stack([tensor(predict(pi,images,ids,k)).log_softmax(-1) for k in range(3)])
    # In demo_0 the soup is the first object released over the basket at t=210.
    target=tensor(np.where(idx<210,1,2));j=torch.arange(len(idx),device='cuda')
    p=score[0];q=score[target,j];bad=score[3-target,j];rows=[]
    for name,lp in [('student',p),('subgoal',q),('other',bad)]:
        nll=-lp.gather(-1,ref).squeeze(-1);kl=(lp.exp()*(lp-p)).sum(-1)
        for i,t in enumerate(idx):rows.append(dict(mode=name,t=t,nll=nll[i].mean().item(),motion=nll[i,:6].mean().item(),kl=kl[i].mean().item()))
        print('demo diagnostic',name,nll.mean().item(),nll[:,:6].mean().item(),kl.mean().item())
    write('teacher_check.csv',rows)
    u=np.random.default_rng(95783).random((len(images),7));buf=[]
    for i in range(0,len(images),10):buf.append(pi.act(images[i:i+10],u[i:i+10]))
    _,sample,_,logits,z=[np.concatenate(b) for b in zip(*buf)]
    np.savez(ck/'emdata.npz',u=u,idx=idx,ids=sample,logits=logits,z=z)

def prepare(pi):
    records=[];table=[]
    for seed in range(83200,83204):
        files=[root/'traces'/f'base_{seed}_{i}.npz' for i in range(8)]
        y=np.array([int(np.load(f)['success']) for f in files]);adv=(y-y.mean())/(y.std()+1e-8)
        for i,f in enumerate(files):
            with np.load(f) as d:
                n=len(d['reward']);idx=np.arange(0,n,6);post=d['post'][:,-2:];pre=d['pre'][:,-2:];mode=np.zeros(len(idx),int)
                if y[i]:
                    for j,t in enumerate(idx):
                        reached=(post[t:]>pre[t]).any(1);assert reached.any()
                        mode[j]=1+int(np.argmax(post[t+int(reached.argmax())]-pre[t]))
                records.append((d['hidden'][idx],d['logits'][idx],d['ids'][idx],d['rgb'][idx],mode,np.full(len(idx),adv[i],np.float32),np.full(len(idx),y[i]),np.full(len(idx),1/len(idx),np.float32)))
                table.extend([dict(seed=seed,rep=i,t=t,ok=y[i],adv=adv[i],teacher=m) for t,m in zip(idx,mode)])
    write('routes.csv',table)
    z,logits,ids,rgb,mode,adv,ok,wt=map(np.concatenate,zip(*records));teacher=logits.copy()
    # Hold the actual sampled prefix fixed across student and teacher.
    for k in [1,2]:
        mask=mode==k
        if mask.any():teacher[mask]=predict(pi,rgb[mask],ids[mask],k)
    np.savez(ck/'batch.npz',z=z,logits=logits,ids=ids,mode=mode,adv=adv,ok=ok,wt=wt,teacher=teacher)
    print('training decisions',len(z),'teacher prompts',np.bincount(mode))

def train(arm):
    start=time.monotonic();em=arm=='em';d=np.load(ck/('emdata.npz' if em else 'batch.npz'))
    h=tensor(d['z']).float();base=tensor(d['logits']).float();old=base.log_softmax(-1);ids=tensor(d['ids']-lo).long()[...,None]
    oldp=old.gather(-1,ids).squeeze(-1);delta=torch.zeros((256,4096),device='cuda',requires_grad=True)
    if not em:
        adv=tensor(d['adv'])[:,None];ok=tensor(d['ok']).bool();w=tensor(d['wt']);q=tensor(d['teacher']).float().log_softmax(-1)
        def avg(x,mask):return (x.mean(-1)[mask]*w[mask]).sum()/w[mask].sum()
    opt=torch.optim.Adam([delta],lr=2e-5);rows=[]
    for step in range(11):
        lp=(base+h@delta.T).log_softmax(-1);logp=lp.gather(-1,ids).squeeze(-1);ent=-(lp.exp()*lp).sum(-1);kl=(old.exp()*(old-lp)).sum(-1)
        row=dict(arm=arm,step=step,norm=delta.norm().item(),kl=kl.mean().item(),H=ent.mean().item())
        if em:loss=ent.mean()
        else:
            r=(logp-oldp).exp();pg=-torch.minimum(r*adv,r.clamp(.8,1.2)*adv);kd=(q.exp()*(q-lp)).sum(-1)
            sd=avg(kd,ok);gr=avg(pg,~ok);van=avg(pg,torch.ones_like(ok))
            sg,gg=[torch.autograd.grad(x,delta,retain_graph=True)[0].flatten() for x in [sd,gr]]
            row.update(sd=sd.item(),gr=gr.item(),sd_norm=sg.norm().item(),gr_norm=gg.norm().item(),cos=torch.nn.functional.cosine_similarity(sg,gg,dim=0).item(),fail_logp=avg(logp-oldp,~ok).item(),succ_logp=avg(logp-oldp,ok).item(),fail_H=avg(ent,~ok).item(),succ_H=avg(ent,ok).item(),clip=((r-1).abs()>.2).float().mean().item())
            alpha=w[ok].sum()/w.sum();loss=dict(grpo=van,route=alpha*sd+(1-alpha)*gr,sd=sd,fail=gr)[arm]
        row.update(loss=loss.item());opt.zero_grad();loss.backward();row['grad']=delta.grad.norm().item();rows.append(row)
        assert torch.isfinite(delta.grad).all()
        if step in [1,5,10]:torch.save(delta.detach().cpu(),ck/f'{arm}_{step}.pt')
        if step<10:opt.step()
    write(arm+'_train.csv',rows);print('fit',arm,time.monotonic()-start,rows[-1])

if __name__=='__main__':
    pi=Native();t=time.monotonic();teacher_check(pi);print('demo seconds',time.monotonic()-t);t=time.monotonic();prepare(pi);print('teacher + data seconds',time.monotonic()-t)
    d=np.load(ck/'batch.npz');h=tensor(d['z']).bfloat16();w=pi.lm.lm_head.weight[lo:hi];x=(h@w.T).float();z=tensor(d['logits']).float()
    print('old projection check abs max, mean, KL',float((x-z).abs().max()),float((x-z).abs().mean()),float((z.softmax(-1)*(z.log_softmax(-1)-x.log_softmax(-1))).sum(-1).mean()))
    for arm in ['grpo','route','sd','fail','em']:train(arm)
