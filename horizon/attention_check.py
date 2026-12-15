"""Research host CPU integration check only. Never reads O/P trajectories or saves a policy."""
import os
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
import json,math,sys
from pathlib import Path
import torch
import numpy as np
from expand import read,save,sha,tasks,check
from policy import Native, OpenVLAConfig, OpenVLAForActionPrediction, LlamaTokenizerFast, root,lo,hi

d=Path('horizon/attention_check')
def divergence(a,b):
    x,y=a.double().log_softmax(-1),b.double().log_softmax(-1)
    result=(x.exp()*(x-y)).sum(-1).mean(1)
    assert torch.isfinite(result).all() and (result>=-1e-14).all()
    return result

def frame(s):
    index=Path('horizon/expand/episodes.csv')
    assert sha(index)=='c16b1d7b5bbc901da54eb67d0e230ebfcdb7afa4b2eec3cc0eb57d631e403794'
    row,=[r for r in read(index) if r['seed']==str(s) and r['rep']=='0']
    p=Path(row['file'])
    assert row=={k:str(v) for k,v in check(p,2,s,0).items()}
    with np.load(p,allow_pickle=False) as x:
        assert x['idx'][0]==0
        return x['rgb'][0],x['ids'][0],x['logits'][0],row['sha256']

@torch.no_grad()
def prefix():
    samples=[frame(s) for s in (97300,97301)]
    imgs,tok,gpu,hashes=zip(*samples)
    target=torch.tensor(np.stack(tok),dtype=torch.long)
    assert target.shape==(2,7) and ((target>=lo)&(target<hi)).all()
    cfg=OpenVLAConfig.from_pretrained(root)
    cfg._attn_implementation='sdpa'
    pi=object.__new__(Native)
    pi.model,info=OpenVLAForActionPrediction.from_pretrained(root,config=cfg,torch_dtype=torch.bfloat16,
       attn_implementation='sdpa',output_loading_info=True,low_cpu_mem_usage=False)
    assert not any(info.values()) and sum(p.numel() for p in pi.model.parameters())==7541237184
    pi.model.eval().requires_grad_(False)
    pi.lm=pi.model.language_model
    lm=pi.lm.model
    assert len(lm.layers)==32 and all(p.device.type=='cpu' for p in pi.model.parameters())
    print('loaded',torch.__version__,flush=True)
    t=LlamaTokenizerFast.from_pretrained(root)
    prompt=t('In: What action should the robot take to '+tasks[2][1]+'?\nOut:',return_tensors='pt').input_ids
    if prompt[0,-1]!=29871:prompt=torch.cat((prompt,prompt.new_tensor([[29871]])),1)
    pre=json.loads((root/'preprocessor_config.json').read_text())
    norm=pre['tvf_normalize_params']
    mean,std=[torch.tensor([v[k] for v in norm]).view(1,2,3,1,1) for k in ('mean','std')]
    grid=torch.linspace(-.9**.5,.9**.5,224)
    xy=torch.stack(torch.meshgrid(grid,grid,indexing='xy'),-1)[None]
    x=torch.tensor(np.stack(imgs)).float().permute(0,3,1,2)
    crop=torch.nn.functional.grid_sample(x,xy.expand(len(imgs),-1,-1,-1),align_corners=True).round()/255
    pix=((crop[:,None]-mean)/std).flatten(1,2).bfloat16()
    emb=pi.embed(pix,prompt)
    # Last prompt position predicts action 0, next six positions use logged preceding actions.
    emb=torch.cat((emb,lm.embed_tokens(target[:,:6])),1)
    print('embeddings',tuple(emb.shape),flush=True)
    output=lm(inputs_embeds=emb,use_cache=False,output_hidden_states=True,return_dict=True)
    z=pi.lm.lm_head(output.last_hidden_state[:,-7:]).float()[:,:,lo:hi].contiguous()
    frozen=output.hidden_states[28].clone()
    assert len(output.hidden_states)==33 and frozen.shape==emb.shape
    ref=torch.tensor(np.stack(gpu)).float()
    gap=(z-ref).abs()
    hist=divergence(ref,z)
    meta=dict(hist_kl_train=hist[0].item(),hist_kl_probe=hist[1].item(),tokens=emb.size(1),prompt=prompt.size(1),cache_bytes=frozen[0].numel()*frozen.element_size(),
              hist_mean_abs=gap.mean().item(),hist_max_abs=gap.max().item(),
              hist_argmax_agree=int((z.argmax(-1)==ref.argmax(-1)).sum()),train=hashes[0],probe=hashes[1])
    print('cache',meta,flush=True)
    return lm.layers[28:],lm.norm,pi.lm.lm_head,frozen,target-lo,z,meta

class Update(torch.nn.Module):
    def __init__(self,base,rank):
        super().__init__()
        self.base=base
        assert tuple(base.weight.shape)==(4096,4096) and not base.weight.requires_grad
        self.a=torch.nn.Parameter(torch.empty(rank,4096))
        torch.nn.init.kaiming_uniform_(self.a,a=math.sqrt(5))
        self.b=torch.nn.Parameter(torch.zeros(4096,rank))
    def forward(self,x):
        return self.base(x)+((x.float()@self.a.T)@self.b.T).to(x.dtype)

def diagnostic():
    assert sys.argv[1:]==['--check'] and torch.get_num_threads()<=2
    torch.manual_seed(613281)
    layers,norm,head,h,y,base,meta=prefix()
    pos=torch.arange(h.size(1))
    def features(x):
        for block in layers:
            x=block(x,position_ids=pos[None],cache_position=pos,use_cache=False)[0]
        return norm(x[:,-7:])
    def logits(v):return head(v)[:,:,lo:hi].float()
    def nll(z,t):return -z.log_softmax(-1).gather(-1,t[...,None]).mean()
    with torch.no_grad():
        v=features(h)
        assert torch.equal(base,logits(v))
        corrupt=h.clone()
        corrupt[:,-1]=0
        test=logits(features(corrupt))
        assert torch.equal(test[:,:-1],base[:,:-1]) and not torch.equal(test[:,-1],base[:,-1])
    results=[]
    for kind,depth,rank in [('four_qv',4,2),('last_qv',1,8),('projected_head',0,0)]:
        torch.manual_seed(613282)
        adapters=[]
        if depth:
            for layer in list(layers)[-depth:]:
                for name in ('q_proj','v_proj'):
                    m=layer.self_attn
                    update=Update(getattr(m,name),rank)
                    setattr(m,name,update)
                    adapters.append((m,name,update))
            params=[p for p in layers.parameters() if p.requires_grad]
            def predict(idx):return logits(features(h[idx]))
        else:
            projection=torch.randn(4096,512)/64
            delta=torch.zeros(512,256,requires_grad=True)
            params=[delta]
            def predict(idx):return base[idx]+(v[idx].float()@projection)@delta
        assert sum(p.numel() for p in params)==131072
        assert torch.equal(predict(slice(None)),base)
        opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=0.)
        start=[p.detach().clone() for p in params]
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            loss=nll(predict(slice(0,1)),y[:1])
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
            assert all(bool(u.a.grad.any())==bool(step) and bool(u.b.grad.any()) for _,_,u in adapters)
            assert all(p.grad is None for p in layers.parameters() if not p.requires_grad)
            assert all(p.grad is None for p in list(norm.parameters())+list(head.parameters()))
            grad=sum(float(p.grad.square().sum()) for p in params)**.5
            assert math.isfinite(grad) and grad>0
            opt.step()
            with torch.no_grad():
                z=predict(slice(None))
                kl=divergence(base,z)
                assert torch.isfinite(z).all() and not torch.equal(z[0],base[0])
                change=sum(float((p-p0).square().sum()) for p,p0 in zip(params,start))**.5
                assert change>0 and (not step or all(not torch.equal(p,p0) for p,p0 in zip(params,start)))
                row=dict(arm=kind,step=step+1,rank=rank,params=131072,gradient=grad,update=change,
                     nll_before=loss.item(),nll_after=nll(z[:1],y[:1]).item(),probe_kl=kl[1].item(),
                     train_kl=kl[0].item(),**meta,script=sha(Path(__file__)))
                results.append(row)
                print(kind,step,grad,change,row['nll_after'],row['probe_kl'],flush=True)
        for m,name,u in adapters:setattr(m,name,u.base)
        assert torch.equal(logits(features(h)),base)
    d.mkdir(exist_ok=True)
    prior=read(d/'unit.csv')
    assert len(prior)==len(results)==6
    for a,b in zip(prior,results):
        for key in a:
            if key not in ('train_kl','probe_kl','script'):assert str(b[key])==a[key],key
        for key in ('train_kl','probe_kl'):assert abs(float(a[key])-b[key])<1e-6
    out=d/'checked.csv'
    if out.exists():assert read(out)==[{k:str(v) for k,v in r.items()} for r in results]
    else:save(out,results)
    print('verified attention_check',sha(out))

if __name__=='__main__':diagnostic()
