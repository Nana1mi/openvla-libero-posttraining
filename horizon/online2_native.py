"""Original native.act, instrumented to retain both FP32 base and exact behavior logits."""
from policy import Native,torch,lo,hi,decode,np
class Logged(Native):
    @torch.inference_mode()
    def act(self,imgs,u,check=False,temp=None,delta=None):
        pix=self.pixels(imgs);emb=self.embed(pix,self.ids);past=None;ids=[];hs=[];ls=[];hid=[];pre=[]
        u=torch.as_tensor(u,device='cuda',dtype=torch.float32)
        for j in range(7):
            ret=self.lm.model(inputs_embeds=emb,past_key_values=past,use_cache=True,return_dict=True)
            past=ret.past_key_values;z=ret.last_hidden_state[:,-1];hid.append(z)
            logits=self.lm.lm_head(z).float()
            pre.append(logits[:,lo:hi].clone())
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
        return a,ids,torch.stack(hs,1).cpu().numpy(),torch.stack(ls,1).cpu().numpy(),torch.stack(hid,1).half().cpu().numpy(),torch.stack(pre,1).cpu().numpy()
