"""Three aligned within-action prefixes, with a common noise draw for P and Q."""
from pathlib import Path
import time
import numpy as np
import torch
from verify import read,save,sha
from coverage_probe import sets

root=Path('horizon/prefix_paths')
selection=Path('horizon/eight/resampled.csv')
sources=('logged','fresh','guided')
objects=(('alphabet soup','tomato sauce'),('alphabet soup','cream cheese box'))

def examples():
    assert sha(selection)=='0062fc77c576613548977e332217d5a6a990ccaf31bd496969da07901d23bc58'
    _,folder,stamp=sets[0];assert sha(folder/'manifest.csv')==stamp
    hashes={r['file']:r['sha256'] for r in read(folder/'manifest.csv')}
    for row in read(selection):
        seed=int(row['seed']);j=int(row['orig']);k=int(row['task'])
        p=folder/'raw'/f't{seed}.npz';r=folder/'raw'/f'r{seed}_{j}.npz'
        assert sha(p)==hashes[str(p)] and sha(r)==hashes[str(r)]
        with np.load(p) as x,np.load(r) as y:
            ix=x['rep']==j;target=int(x['target']);step=y['idx'];rgb=y['rgb']
            assert int(x['seed'])==seed and int(x['task'])==k and int(y['ok'])==1
            np.testing.assert_array_equal(step,x['step'][ix])
            ids=y['ids'][step];np.testing.assert_array_equal(ids,x['ids'][ix])
            done=y['pre'][step,-2:];assert (done.sum(1)==1).all() and (done[:,target]==0).all()
            assert len(rgb)==len(ids) and ids.shape[1]==7 and ids.min()>=31744 and ids.max()<32000
            task='put both the '+objects[k][0]+' and the '+objects[k][1]+' in the basket'
            prompt=task+'; next put the '+objects[k][target]+' in the basket'
            u=np.random.default_rng(307121+seed).random(ids.shape).astype(np.float32)
            yield seed,k,j,task,prompt,dict(rgb=rgb,step=step,ids=ids,u=u,z=x['z'][ix],pos=x['pos'][ix],h=x['h'][ix])

def draw(z,u):
    cdf=z.float().log_softmax(-1).exp().cumsum(-1)
    return (cdf<u[...,None]).sum(-1).clamp_max(255)+31744

@torch.inference_mode()
def generate(pi,task,prompt,rgb,logged,u):
    # Separate KV histories for the two prompts; identical emitted prefix per pair.
    n=len(rgb);pix=pi.pixels(rgb);device=pix.device
    emb=[pi.embed(pix,pi.prompt(text)).repeat(3,1,1) for text in (task,prompt)]
    past=[None,None];logged=torch.as_tensor(logged,device=device);u=torch.as_tensor(u,device=device)
    ids=[];hidden=[];old=[];target=[]
    for j in range(7):
        outputs=[]
        for i in (0,1):
            res=pi.lm.model(inputs_embeds=emb[i],past_key_values=past[i],use_cache=True,return_dict=True)
            past[i]=res.past_key_values;h=res.last_hidden_state[:,-1]
            outputs.append(pi.lm.lm_head(h)[:,31744:32000].float().reshape(3,n,256))
            if i==0:hidden.append(h.half().reshape(3,n,-1))
        p,q=outputs;old.append(p);target.append(q)
        tokens=torch.stack([logged[:,j],draw(p[1],u[:,j]),draw(q[2],u[:,j])])
        ids.append(tokens)
        if j<6:emb=[pi.lm.model.embed_tokens(tokens.reshape(-1,1))]*2
    return {k:torch.stack(v,2).cpu().numpy() for k,v in zip(('ids','h','z','pos'),(ids,hidden,old,target))}

def validate(data,ref):
    ids=data['ids'];n=len(ref['ids']);assert ids.shape==(3,n,7) and ids.min()>=31744 and ids.max()<32000
    np.testing.assert_array_equal(ids[0],ref['ids'])
    for i,key in [(1,'z'),(2,'pos')]:
        z=torch.from_numpy(data[key][i]);u=torch.from_numpy(ref['u'])
        cdf=z.double().softmax(-1).cumsum(-1);ix=torch.from_numpy(ids[i]).long()-31744
        right=cdf.gather(-1,ix[...,None]).squeeze(-1)
        left=cdf.gather(-1,(ix-1).clamp_min(0)[...,None]).squeeze(-1)*(ix>0)
        assert ((left<=u+2e-6)&(u<=right+2e-6)).all()
    for key in ('z','pos','h'):
        a=data[key];assert a.shape==(3,n,7,ref[key].shape[-1]) and np.isfinite(a).all()
        for i,j in ((0,1),(1,2),(0,2)):
            same=np.ones((n,7),dtype=bool);same[:,1:]=np.logical_and.accumulate(ids[i,:,:6]==ids[j,:,:6],axis=1)
            np.testing.assert_array_equal(a[i][same],a[j][same])
    def tv(a,b):return .5*(torch.from_numpy(a).double().softmax(-1)-torch.from_numpy(b).double().softmax(-1)).abs().sum(-1)
    return dict(replay_base_tv=float(tv(data['z'][0],ref['z']).mean()),
                replay_teacher_tv=float(tv(data['pos'][0],ref['pos']).mean()),
                disagreement=float(np.mean(ids[1]!=ids[2])),
                shift_policy=float(tv(data['z'][1],data['z'][2]).mean()),
                shift_teacher=float(tv(data['pos'][1],data['pos'][2]).mean()))

def cache(pi):
    path=root/'index.csv';table=read(path) if path.exists() else [];rows=[];parts=[]
    for seed,k,j,task,prompt,d in examples():
        f=root/f'{seed}.npz';n=len(d['ids']);start=time.monotonic()
        meta=dict(seed=seed,task=k,rep=j,base=task,teacher=prompt,frames=n,code=sha(Path(__file__)),
                  policy=sha(Path('native/policy.py')),selection=sha(selection))
        if len(rows)<len(table):
            row=table[len(rows)];assert all(row[key]==str(v) for key,v in meta.items()) and sha(f)==row['sha256']
            with np.load(f) as x:
                for key in ('step','u'):np.testing.assert_array_equal(x[key],d[key])
                data={key:x[key] for key in ('ids','z','pos','h')}
            validate(data,d)
        else:
            assert pi is not None and not f.exists()
            blocks=[generate(pi,task,prompt,*(d[key][i:i+5] for key in ('rgb','ids','u'))) for i in range(0,n,5)]
            data={key:np.concatenate([b[key] for b in blocks],axis=1) for key in blocks[0]}
            metrics=validate(data,d)
            tmp=f.with_suffix('.part.npz');np.savez(tmp,**data,step=d['step'],u=d['u']);tmp.replace(f)
            row=dict(**meta,**metrics,sha256=sha(f),seconds=time.monotonic()-start)
            print('cached',row,flush=True);save(path,rows+[row])
        rows.append(row);data['w']=np.full(n,1/(8*n));parts.append(data)
    assert len(rows)==8 and len(table)<=8 and sum(len(p['w']) for p in parts)==152
    return {key:np.concatenate([p[key] for p in parts],axis=0 if key=='w' else 1) for key in parts[0]}
