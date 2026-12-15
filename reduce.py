"""CPU audit and compact summaries. Run inside the experiment directory."""
import csv,json,hashlib,sys
from pathlib import Path
import numpy as np
def read(p):return json.loads(Path(p).read_text())
def write(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
def discrete(a,p,bw):
    # Mean marginal entropy after quantization; not the entropy of the joint flow.
    z=np.floor(a/bw+.5);z[:,:,6]=a[:,:,6]>0
    prob=np.einsum('ijtd,j->itd',z[:,None]==z[None,:],p)
    return -np.einsum('itd,i->td',np.log(prob),p).mean(1)
def stages(r):
    frames=r['frames']; initial=np.array(frames[0]['pos']); prev=initial;out=[]
    for f in frames:
        pos=np.array(f['pos']);ee=np.array(f['ee']);dist=np.linalg.norm(pos-ee,axis=-1)
        k=int(np.argmin(dist+np.array(f['pred'])*.35));dz=pos[k,2]-initial[k,2]
        if dz>.03 and dist[k]<.14:
            phase='lift' if pos[k,2]-prev[k,2]>.002 else 'carry'
            if pos[k,2]-prev[k,2]<-.002:phase='lower'
        elif dist[k]<.09:phase='close' if abs(f['grip'][0]-f['grip'][1])<.065 else 'align'
        else:phase='reach'
        prev=pos;out.append(phase)
    return np.array(out)
def audit(path):
    r=read(path);name=r['name'];n=r['steps'];assert len(r['frames'])==n+1
    assert all(r['frames'][-1]['pred'])==r['ok'] and not any(all(f['pred']) for f in r['frames'][:-1])
    assert r['ok'] or n==400
    assert len(r['ch'])==(n+49)//50
    phases=stages(r);out=[];arm=r['arm'];detail=arm in ['E0','EM2'] and r['seed']<81400
    base=dict(name=name,arm=arm,seed=r['seed'],rep=r['rep'],initial=r['initial'],ok=r['ok'],steps=n)
    if arm not in ['Teacher','B0','smoke']:w=np.array(read('ck/'+arm+'.json')['w'])
    else:w=np.zeros(49)
    raw=Path('raw')/(name+'.npz');sha=hashlib.sha256(raw.read_bytes()).hexdigest()
    with np.load(raw) as z:
        actions=z['actions'];assert actions.shape==(n,7) and z['states'].shape[0]==n
        for j,c in enumerate(r['ch']):
            off=j*50;m=min(50,n-off);p=np.array(c['p']);idx=c['i'];a=z[f'{j}_a']
            assert a.shape==(8,50,7) and np.array_equal(actions[off:off+m],a[idx,:m])
            for cam in ['image','image2']:assert z[f'{j}_observation.images.{cam}'].shape==(1,3,256,256)
            assert z[f'{j}_observation.state'].shape==(1,8)
            assert abs(p.sum()-1)<1e-5 and idx==np.searchsorted(p.cumsum()/p.sum(),c['u'])
            if arm!='Teacher':
                logits=np.array(c['x'])@w;probs=np.exp(logits);probs/=probs.sum()
                assert np.max(abs(probs-p))<1e-5
            assert abs(-p@np.log(p)-c['h'])<1e-5 and abs(np.log(p[idx])-c['lp'])<1e-5
            hh=discrete(a,np.ones(8)/8,.1);hs=discrete(a,p,.1)
            d=dict(**base,j=j,valid=m,h=c['h'],nll=-c['lp'],raw_h=hh.mean(),sample_h=hs.mean(),maxp=p.max(),
                   phase=phases[off],progress=sum(r['frames'][off]['pred']),sec=c['dt'],chosen=idx,proposal_sha=hashlib.sha256(a.tobytes()).hexdigest())
            if detail:
                for bw in [.05,.2]:d['bw'+str(bw)]=discrete(a,np.ones(8)/8,bw).mean()
                for phase in ['reach','align','close','lift','carry','lower']:
                    mask=phases[off:off+m]==phase;d[phase+'_n']=int(mask.sum());d[phase+'_sum']=hh[:m][mask].sum()
            out.append(d)
    pred=np.array([f['pred'] for f in r['frames']]);first=next((i for i,v in enumerate(pred) if any(v)),None)
    base.update(seconds=r['seconds'],raw_sha=sha,first_goal=first,final_goals=int(pred[-1].sum()),lost=int((np.diff(pred.astype(int),axis=0)<0).any()),
                lifted=int(((np.array([f['pos'] for f in r['frames']])[:,:,2]-np.array(r['frames'][0]['pos'])[:,2])>.03).any()),
                inference=sum(v['sec'] for v in out),chunks=len(out))
    for k in ['h','raw_h','sample_h','nll','maxp']:
        y=np.array([v[k] for v in out]);base[k]=y.mean();base[k+'_first3']=y[:3].mean();base[k+'_first']=y[0]
    return base,out
if __name__=='__main__':
    split=sys.argv[1];prefix={'train':'E0_812','warm':'EM2_812','eval':'*814','smoke':'smoke_811'}[split]
    episodes=[];chunks=[]
    for path in sorted(Path('data').glob(prefix+'*.json')):
        r,rows=audit(path);episodes.append(r);chunks.extend(rows)
    for seed in set(r['seed'] for r in episodes):
        assert len({r['initial'] for r in episodes if r['seed']==seed})==1
    if split=='eval':
        for s in set(r['seed'] for r in episodes):
            assert len({r['proposal_sha'] for r in chunks if r['seed']==s and r['j']==0})==1
    write(split+'_episodes.csv',episodes);write(split+'_chunks.csv',chunks)
    print(split,len(episodes),sum(r['ok'] for r in episodes),len(chunks),sum(r['steps'] for r in episodes))
