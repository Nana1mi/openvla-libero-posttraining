"""Oracle phase-switch probe. All seven arms are evaluated in a single batch."""
from pathlib import Path
from rep import sha,save,records,torch,previous
import evaluate as ev

root=Path('horizon/transfer')
names=['base','opsd','late_opsd','early_opsd','sft','late_sft','early_sft']

class Switched(ev.Native):
    def begin(self,envs,after):
        self.envs=envs;self.after=after;self.fired=[False]*len(envs);self.t=0
        self.when=[-1]*len(envs)

    def act(self,imgs,u,delta):
        assert len(imgs)==len(self.envs)==len(delta)==len(self.after)
        for i,e in enumerate(self.envs):
            if not self.fired[i] and ev.frame(e)[-2:].sum()>=1:
                assert self.t>0
                self.fired[i]=True;self.when[i]=self.t
        mask=torch.as_tensor(self.fired,device=delta.device)[:,None,None]
        self.t+=1
        return super().act(imgs,u,delta=torch.where(mask,self.after,delta))

def main():
    ev.out=root/'test';ev.out.mkdir(parents=True,exist_ok=True);ev.names=names;ev.cap=520
    table={r['arm']:r for r in records(Path('horizon/rep/weights.csv'))}
    heads={'base':torch.zeros(256,4096)};meta=[]
    for a in names[1:]:
        key=a.split('_')[-1];r=table[key];p=previous/'ck'/f'{key}.pt'
        assert str(p)==r['path'] and sha(p)==r['sha256']
        heads[key]=torch.load(p,map_location='cpu',weights_only=True)
        meta.append(dict(arm=a,path=str(p),sha256=r['sha256'],early='base' if a.startswith('late_') else key,late='base' if a.startswith('early_') else key))
    assert not records(root/'weights.csv') or records(root/'weights.csv')==meta
    save(root/'weights.csv',meta)
    def bundle(phase):return torch.stack([heads['base']]+[heads[r[phase]] for r in meta]).cuda()
    pre=bundle('early');after=bundle('late').repeat(3,1,1)
    assert torch.isfinite(pre).all() and torch.isfinite(after).all()
    pi=Switched();path=root/'episodes.csv';rows=records(path)
    for r in rows:assert sha(ev.out/f"{r['seed']}_{r['arm']}.npz")==r['sha256']
    for k in range(3):
        es=[]
        try:
            for offset in (0,3):
                first=96100+k*100+offset;seeds=list(range(first,first+3))
                done=[r for r in rows if int(r['seed']) in seeds]
                if done:
                    assert [(int(r['seed']),r['arm']) for r in done]==[(s,a) for s in seeds for a in names]
                    continue
                while len(es)<len(after):es.append(ev.env(k))
                pi.begin(es,after);batch=ev.evaluate(pi,es,k,seeds,pre)
                for r,t in zip(batch,pi.when):
                    assert r['first']==t or (r['first']==r['n'] and t==-1)
                    r['trigger_seen_at_next_call']=t
                rows.extend(batch);save(path,rows)
        finally:
            for e in es:e.close()
    assert len(rows)==126

if __name__=='__main__':main()
