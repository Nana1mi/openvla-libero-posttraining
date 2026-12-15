"""Post hoc entropy decomposition on the COMPLETED initial panel only. No training."""
from oneshot_fit import load_state,root,sha,checkpoint,read,fixed,torch,os,np,Path
from statistics import mean
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
torch.set_num_threads(1)
assert len(read(root/'round0_summary.csv'))==3
states={k:load_state(k)['delta'] for k in 'ABS'}
result=[]
with torch.no_grad():
    for arm in 'ABS':
        records=read(root/('eval_'+arm)/'checked.csv')
        assert len(records)==24 and records==read(root/('eval_'+arm)/'episodes.csv')
        for r in records:
            f=Path(r['file'])
            assert r['label']==arm and r['policy']==sha(checkpoint(arm)) and sha(f)==r['sha256']
            with np.load(f,allow_pickle=False) as z:
                n=int(r['n']);assert n>=100
                base=torch.from_numpy(z['logits']).float()
                hidden=torch.from_numpy(z['hidden']).float()
                old=torch.from_numpy(z['old'])
                p0=base.log_softmax(-1)
                for label,w in states.items():
                    logits=base+hidden@w.T
                    if label==arm:assert float((logits-old).abs().max())<1e-4
                    p=logits.log_softmax(-1)
                    entropy=-(p.exp()*p).sum(-1)
                    kl=(p0.exp()*(p0-p)).sum(-1)
                    if label==arm:assert abs(float(entropy.mean())-float(r['H']))<1e-5
                    result.append(dict(behavior=arm,score=label,seed=r['seed'],n=n,
                        H=float(entropy.double().mean()),H100=float(entropy[:100].double().mean()),
                        KL=float(kl.double().mean()),KL100=float(kl[:100].double().mean())))
fixed(root/'initial_cross.csv',result)
summary=[]
for arm in 'ABS':
    for label in 'ABS':
        g=[r for r in result if r['behavior']==arm and r['score']==label]
        assert len(g)==24
        summary.append(dict(behavior=arm,score=label,
          H_token=sum(r['n']*r['H'] for r in g)/sum(r['n'] for r in g),
          H_layout=mean(r['H'] for r in g),H100=mean(r['H100'] for r in g),
          KL_layout=mean(r['KL'] for r in g),KL100=mean(r['KL100'] for r in g)))
fixed(root/'initial_cross_summary.csv',summary)
print('verified initial 72 trajectories and 216 scores')
