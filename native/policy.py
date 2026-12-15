import torch,numpy as np,json,io,time
from pathlib import Path
from PIL import Image
from transformers import LlamaTokenizerFast
from openvla.modeling_prismatic import OpenVLAForActionPrediction,OpenVLAConfig
root=Path('native/model')
task='put both the alphabet soup and the tomato sauce in the basket'
lo,hi=31744,32000
def decode(ids,stats):
    norm=-1+(2*np.clip(31999-ids,0,254)+1)/255
    low=np.array(stats['q01']);high=np.array(stats['q99'])
    a=np.where(stats['mask'],low+.5*(norm+1)*(high-low),norm)
    return a
def image(obs):
    buf=io.BytesIO();Image.fromarray(obs['agentview_image'][::-1,::-1]).save(buf,'JPEG',quality=95);buf.seek(0)
    return np.asarray(Image.open(buf).resize((224,224),Image.Resampling.LANCZOS))
class Native:
    def __init__(self):
        t=time.monotonic();cfg=OpenVLAConfig.from_pretrained(root);cfg._attn_implementation='sdpa'
        self.model,info=OpenVLAForActionPrediction.from_pretrained(root,config=cfg,torch_dtype=torch.bfloat16,attn_implementation='sdpa',output_loading_info=True,low_cpu_mem_usage=False)
        assert not any(info.values()),info
        self.model.eval().requires_grad_(False).cuda();self.lm=self.model.language_model
        self.stats=self.model.get_action_stats('libero_10');self.tokenizer=LlamaTokenizerFast.from_pretrained(root)
        self.ids=self.prompt(task)
        assert self.model.vocab_size==32000 and self.model.get_action_dim('libero_10')==7
        self.pre=json.loads((root/'preprocessor_config.json').read_text())
        norm=self.pre['tvf_normalize_params'];self.norm=[torch.tensor([d[k] for d in norm],device='cuda').view(1,2,3,1,1) for k in ['mean','std']]
        lin=torch.linspace(-.9**.5,.9**.5,224,device='cuda');self.grid=torch.stack(torch.meshgrid(lin,lin,indexing='xy'),-1)[None]
        print('native_loaded',sum(p.numel() for p in self.model.parameters()),self.ids.tolist(),time.monotonic()-t,info)
    def prompt(self,instruction):
        ids=self.tokenizer(f'In: What action should the robot take to {instruction}?\nOut:',return_tensors='pt').input_ids.cuda()
        if ids[0,-1]!=29871:ids=torch.cat((ids,ids.new_tensor([[29871]])),1)
        return ids
    def pixels(self,imgs):
        x=torch.as_tensor(np.stack(imgs),device='cuda').float().permute(0,3,1,2)
        crop=torch.nn.functional.grid_sample(x,self.grid.expand(len(x),-1,-1,-1),align_corners=True).round()/255
        return ((crop[:,None]-self.norm[0])/self.norm[1]).flatten(1,2).bfloat16()
    def embed(self,pix,ids):
        text=self.lm.model.embed_tokens(ids.expand(len(pix),-1))
        vision=self.model.projector(self.model.vision_backbone(pix))
        return torch.cat([text[:,:1],vision,text[:,1:]],1)
    @torch.inference_mode()
    def act(self,imgs,u,check=False,temp=None,delta=None):
        pix=self.pixels(imgs);emb=self.embed(pix,self.ids);past=None;ids=[];hs=[];ls=[];hid=[]
        u=torch.as_tensor(u,device='cuda',dtype=torch.float32)
        for j in range(7):
            ret=self.lm.model(inputs_embeds=emb,past_key_values=past,use_cache=True,return_dict=True)
            past=ret.past_key_values;z=ret.last_hidden_state[:,-1];hid.append(z)
            logits=self.lm.lm_head(z).float()
            if delta is not None:logits[:,lo:hi]+=torch.bmm(delta,z.float().unsqueeze(2)).squeeze(2)
            full=logits.log_softmax(-1)
            masked=logits[:,lo:hi]
            if temp is not None:masked=masked/torch.as_tensor(temp,device='cuda',dtype=torch.float32)[:,None]
            lp=masked.log_softmax(-1)
            H=-(lp.exp()*lp).sum(-1);HF=-(full.exp()*full).sum(-1)
            i=(lp.exp().cumsum(-1)<u[:,j,None]).sum(-1).clamp_max(255) if not check else lp.argmax(-1)
            hs.append(torch.stack([HF,H,full[:,lo:hi].exp().sum(-1),lp.gather(1,i[:,None])[:,0],lp.max(-1).values.exp()],-1))
            ids.append(i+lo);ls.append(logits[:,lo:hi]);emb=self.lm.model.embed_tokens((i+lo)[:,None])
        ids=torch.stack(ids,1).cpu().numpy();a=decode(ids,self.stats)
        if check:
            ref=self.model.predict_action(input_ids=self.ids,pixel_values=pix,attention_mask=torch.ones_like(self.ids),unnorm_key='libero_10',do_sample=False)
            print('official_check',ids,a,ref,np.max(abs(a[0]-ref)));np.testing.assert_allclose(a[0],ref,atol=1e-6)
        a[:,6]=np.where(a[:,6]>.5,-1,1)
        return a,ids,torch.stack(hs,1).cpu().numpy(),torch.stack(ls,1).half().cpu().numpy(),torch.stack(hid,1).half().cpu().numpy()
