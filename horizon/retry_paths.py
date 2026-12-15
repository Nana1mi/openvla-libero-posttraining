"""Secondary CPU checks after endpoint acceptance. Logits only at matched prefixes."""
from retry_eval import root,plan,read,fixed,path,sha,names
import itertools,os,statistics
import numpy as np
def distribution(z):
    v=z.astype(float)
    p=np.exp(v-v.max(-1,keepdims=True))
    return p/p.sum(-1,keepdims=True)
def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    rows=read(root/'episodes.csv');assert len(rows)==len(read(root/'checked_240.csv'))==240
    assert len(read(root/'retention.csv'))==25
    out=[]
    for s in sorted({r['seed'] for r in rows}):
        x={}
        for r in rows:
            if s!=r['seed']:continue
            f=path(r);assert sha(f)==r['sha256']
            with np.load(f,allow_pickle=False) as z:
                x[r['arm']]={k:z[k] for k in ['ids','actions','states','imagesha','u','logits','pre','post','ok']}
        for a,b in itertools.combinations(names,2):
            u=x[a];v=x[b];n=min(len(u['ids']),len(v['ids']))
            change=lambda k:np.flatnonzero((u[k][:n]!=v[k][:n]).ravel())
            ti=change('ids');ac=change('actions')
            tok=int(ti[0]) if len(ti) else -1
            ctrl=int(ac[0]) if len(ac) else -1
            assert tok<0 and ctrl<0 or (tok>=0 and (ctrl<0 or tok<=ctrl))
            j=n if ctrl<0 else ctrl//7+1
            assert np.array_equal(u['u'][:n],v['u'][:n])
            for k in ['states','imagesha','pre']:assert np.array_equal(u[k][:j],v[k][:j]),(s,a,b,k,j)
            assert np.array_equal(u['post'][:j-1],v['post'][:j-1])
            if ctrl<0:assert u['ok']==v['ok'] and len(u['ids'])==len(v['ids'])
            # Only the first coordinate at the initial state has no previous random actions/tokens.
            p,q=[distribution(r['logits'][0,0]) for r in (u,v)]
            kl=float((p*np.log(p/q)).sum())
            tv=float(abs(p-q).sum()/2)
            h=p.cumsum();g=q.cumsum()
            shared=1-float(np.maximum(0,np.minimum(h,g)-np.maximum(h-p,g-q)).sum())
            assert kl>=-1e-12 and tv<=shared+1e-12 and shared<=1+1e-12
            out.append(dict(seed=s,arm0=a,arm1=b,first_token=tok,first_control=ctrl,matched_states=j,
                k0=kl,tv0=tv,quantile0=shared,outcome_change=int(u['ok']!=v['ok'])))
    summary=[]
    for a,b in itertools.combinations(names,2):
        g=[r for r in out if r['arm0']==a and r['arm1']==b];assert len(g)==48
        times=[r['first_control']//7+1 for r in g if r['first_control']>=0]
        summary.append(dict(arm0=a,arm1=b,changed=len(times),median_control_step=statistics.median(times) if times else -1,
              grip_first=sum(r['first_control']%7==6 and r['first_control']>=0 for r in g),
              outcome_change=sum(r['outcome_change'] for r in g),
              **{k:statistics.mean(r[k] for r in g) for k in ['k0','tv0','quantile0']}))
    assert len(out)==480
    fixed(root/'prefixes.csv',out);fixed(root/'onset.csv',summary)
    print('verified paired prefixes',len(out))
if __name__=='__main__':main()
