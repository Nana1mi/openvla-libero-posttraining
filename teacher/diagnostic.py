from analyze import root,raw,read,write,prob,np,sys

def uncertainty():
    d=read('entropy_episodes.csv');res=[];rng=np.random.default_rng(50007)
    for win in ('full','early','late_early'):
        r=[x for x in d if x['window']==win];assert len(r)==36
        y=np.array([int(x['ok']) for x in r]);task=np.array([int(x['task']) for x in r]);idx=[]
        for o in [0,1]:
            pools=[np.where((y==o)&(task==k))[0] for k in range(3)]
            idx.append(np.column_stack([rng.choice(p,(5000,len(p)),replace=True) for p in pools]))
        for name in ['all','xyz','rot','grip','binary']:
            a=np.array([float(x[name]) for x in r]);f=a[idx[0]];s=a[idx[1]];deltas=f[:,:,None]-s[:,None,:]
            auc=((deltas>0)+.5*(deltas==0)).mean((1,2));gap=f.mean(1)-s.mean(1)
            res.append(dict(window=win,metric=name,auc_lo=np.quantile(auc,.025),auc_hi=np.quantile(auc,.975),gap_lo=np.quantile(gap,.025),gap_hi=np.quantile(gap,.975)))
    write('intervals.csv',res)

def contrast():
    pairs=read('paired.csv');rows=[];arms=list(dict.fromkeys(x['arm'] for x in pairs))
    for b in pairs[::7]:
        seed=b['seed'];x=np.load(raw/f'p{seed}.npz');p,lp=prob(x['z']);idx=x['prefix']-31744
        # Positive and negative shifts are evaluated against the same student distribution.
        pos=p[1]-p[0];neg=p[2]-p[0];middle=(p[1]+p[2])/2
        js=.5*(p[1]*(lp[1]-np.log(middle))+p[2]*(lp[2]-np.log(middle))).sum(-1)
        diff=(lp[1]-lp[2])[np.arange(7),idx];c=np.load(raw/f'c{seed}.npz')
        for name,sl in [('xyz',slice(0,3)),('rot',slice(3,6)),('grip',slice(6,7)),('all',slice(None))]:
            a=pos[sl].ravel();z=neg[sl].ravel();norm=np.linalg.norm(a)*np.linalg.norm(z)
            rows.append(dict(seed=seed,split=b['split'],dim=name,cos=a@z/norm if norm>1e-15 else np.nan,js=js[sl].mean(),tv_pm=np.abs(p[1,sl]-p[2,sl]).sum(-1).mean()/2,tv_neutral=np.abs(p[4,sl]-p[0,sl]).sum(-1).mean()/2,contrast=diff[sl].sum(),feedback_std=np.std(c['score']),max_shift=abs(c['bias'][:,sl]).max()))
    write('contrast.csv',rows)
    for dim in ['all','xyz','rot','grip']:
        r=[x for x in rows if x['split']=='validation' and x['dim']==dim]
        if r:print(dim,{k:round(float(np.nanmean([x[k] for x in r])),5) for k in ['cos','js','tv_pm','tv_neutral','contrast']})

if __name__=='__main__':
    if 'ci' in sys.argv:uncertainty()
    if 'contrast' in sys.argv:contrast()
