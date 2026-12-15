import hashlib,json,csv
from pathlib import Path
import numpy as np
def read(p):return json.loads(Path(p).read_text())
def soft(z):
    p=np.exp(z-z.max(axis=-1,keepdims=True));return p/p.sum(-1,keepdims=True)
def state(f):return np.concatenate([f['ee'],*f['pos'],np.multiply(2,f['grip']),np.multiply(.5,f['pred'])])
def verify():
    summaries=[];n=steps=0
    for prefix in ['train','warm','eval','smoke']:
        with open(prefix+'_episodes.csv') as file:
            for r in csv.DictReader(file):
                key=r['name'];raw=Path(f'raw/{key}.npz');row=read('data/'+key+'.json')
                assert hashlib.sha256(raw.read_bytes()).hexdigest()==r['raw_sha']
                pred=np.array([f['pred'] for f in row['frames']]).all(axis=1)
                assert int(pred[-1])==int(r['ok'])==row['ok'] and not pred[:-1].any()
                with np.load(raw) as arr:
                    actions=np.concatenate([arr[str(j)+'_a'][c['i']] for j,c in enumerate(row['ch'])])
                    assert np.array_equal(actions[:len(pred)-1],arr['actions'])
                    assert len(arr['actions'])==len(pred)-1==int(r['steps'])
                n+=1;steps+=len(pred)-1
    for src,arm in [('E0','E2'),('EM2','E6')]:
        rows=[read(f'data/{src}_{s}_{r}.json') for s in range(81200,81208) for r in range(8)]
        R=np.array([r['ok'] for r in rows]).reshape(8,8);adv=((R-R.mean(1)[:,None])/(R.std(1)[:,None]+1e-6)).flatten()
        old=np.array(read(f'ck/{src}.json')['w']); recs=[]
        for ix,r in enumerate(rows):
            with np.load('raw/'+r['name']+'.npz') as arr:
                for j,c in enumerate(r['ch']):
                    a=arr[f'{j}_a'].astype(float);parts=[a[:,i:i+10].mean(1) for i in range(0,50,10)]
                    v=np.column_stack([*parts,a.std(1),np.abs(a-a.mean(0)).mean(1)])
                    x=np.clip((v-v.mean(0))/(v.std(0)+.08),-3,3)
                    assert np.max(abs(x-c['x']))<1e-4 and np.max(abs(soft(x@old)-c['p']))<1e-5
                    recs.append((ix,j,state(r['frames'][50*j]),a,c['i'],x))
        data=read(f'teacher_{src}_64.json')['items'];refs=[v for v in recs if rows[v[0]]['ok']]
        X=[];I=[];Q=[];A=[];O=[];errs=[];tails=0
        for (ix,j,s,a,i,x),v in zip(recs,data,strict=True):
            assert v['name']==rows[ix]['name'] and v['j']==j and abs(v['adv']-adv[ix])<1e-6
            t=min((t for t in refs if t[0]!=ix),key=lambda t:np.linalg.norm(s-t[2]))
            assert rows[t[0]]['name']==v['match'][0]
            if rows[ix]['ok'] and t[1]*50+50>rows[t[0]]['steps']:tails+=1
            loss=np.square(a-t[3][t[4]]).mean((1,2));q=soft(x@old-.7*loss/(loss.std()+.01))
            errs.append(np.max(abs(q-np.exp(v['q']))));X.append(x);I.append(i);Q.append(q);A.append(adv[ix]);O.append(rows[ix]['ok'])
        assert max(errs)<2e-5
        X,I,Q,A,ok=map(np.asarray,[X,I,Q,A,O]);pos=ok==1;neg=~pos;w=old.copy();m=0;u=0;hist=[];p0=soft(X@old);ar=np.arange(len(I))
        for step in range(11):
            p=soft(X@w);l=np.log(p/Q);kl=(p*l).sum(1);ratio=p[ar,I]/p0[ar,I]
            ds=p*(l-kl[:,None]);dg=(p-np.eye(8)[I])*(A*ratio*(ratio>.8))[:,None]
            gs=np.einsum('bif,bi->f',X[pos],ds[pos])/pos.sum();gg=np.einsum('bif,bi->f',X[neg],dg[neg])/neg.sum()
            hist.append(dict(cos=float(gs@gg/(np.linalg.norm(gs)*np.linalg.norm(gg))),ratio=float(np.linalg.norm(gg)/np.linalg.norm(gs)),kl=float(kl[pos].mean())))
            if step<10:
                g=gg+gs;m=.9*m+.1*g;u=.999*u+.001*g*g
                w-=.015*(m/(1-.9**(step+1)))/(np.sqrt(u/(1-.999**(step+1)))+1e-8)
        err=float(np.max(abs(w-read(f'ck/{arm}.json')['w'])))
        summaries.append(dict(arm=arm,n=len(recs),positive=int(pos.sum()),terminal_reference_count=tails,max_teacher_error=float(max(errs)),max_weight_error=err,history=hist))
    result=dict(episodes=n,steps=steps,results=summaries);print(result)
    Path('native/recheck.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':verify()
