"""Leave one entire physical layout out. Never train or score from a partial episode table."""
from pathlib import Path
import csv,random,sys,math
d=Path(__file__).resolve().parent/'option'
def read(n):
    with (d/(n+'.csv')).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def fixed(n,rows):
    p=d/(n+'.csv')
    tab=[{k:format(v,'.10f') if isinstance(v,float) else str(v) for k,v in r.items()} for r in rows]
    if not p.exists():
        with p.open('x',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(tab[0]),lineterminator='\n');w.writeheader();w.writerows(tab)
    assert read(n)==tab
def avg(a):
    a=list(a);return sum(a)/len(a)
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def fit(x,y,t):
    n=len(y);k=len(t);mu=list(map(avg,zip(*x)))
    scale=[math.sqrt(avg((v-u)**2 for v in c)) for u,c in zip(mu,zip(*x))]
    assert min(scale)>1e-9
    z=[[(v-u)/s for v,u,s in zip(row,mu,scale)] for row in x]
    cols=list(zip(*z));a=[[dot(c,b)+n*(i==j) for j,b in enumerate(cols)]+[dot(c,y)] for i,c in enumerate(cols)]
    for j in range(k):
        pivot=a[j][j];assert pivot>0
        a[j]=[v/pivot for v in a[j]]
        for i in range(k):
            if i!=j:a[i]=[v-a[i][j]*u for v,u in zip(a[i],a[j])]
    w=[row[-1] for row in a];b=avg(y)
    residual=[v-b-dot(w,r) for v,r in zip(y,z)]
    assert max(abs(dot(c,residual)/n-u) for c,u in zip(cols,w))<1e-9
    raw=[v/s for v,s in zip(w,scale)];intercept=b-dot(mu,raw)
    return intercept+dot(t,raw),[intercept]+raw
def main():
    plan=read('plan');arms=['A0','B0','A1','B1','AB','BA']
    assert len(plan)==144 and len({r['start'] for r in plan})==24
    texts={};features={};starts={}
    for i,r in enumerate(plan):
        a=r['arm'];s=int(r['seed'])
        assert s==161100+i%24 and a==arms[i//24] and int(r['noise'])==100*s+71+int(a[-1]=='1')
        assert texts.setdefault(a,r['text'])==r['text'] and starts.setdefault(s,r['start'])==r['start']
        v=[float(r['f'+str(j)]) for j in range(8)]
        assert features.setdefault(s,v)==v and all(math.isfinite(val) for val in v)
    assert texts['A0']==texts['A1']=='put both the alphabet soup and the tomato sauce in the basket'
    assert texts['B0']==texts['B1']=='put both the cream cheese box and the butter in the basket'
    assert texts['AB']=='put either the alphabet soup and the tomato sauce or the cream cheese box and the butter in the basket'
    assert texts['BA']=='put either the cream cheese box and the butter or the alphabet soup and the tomato sauce in the basket'
    if sys.argv[1:]==['--plan']:print('verified 144 planned');return
    rows=read('episodes')
    assert len(rows)%12==0 and 0<len(rows)<=144
    y={};images={}
    for r,v in zip(rows,plan):
        assert all(r[k]==v[k] for k in v)
        s=int(r['seed']);a=r['arm'];e=r['end'];n=int(r['n'])
        assert images.setdefault(s,r['image'])==r['image']
        assert len(e)==7 and set(e)<=set('01') and 0<n<=520 and (n==520 or e.count('1')>=2)
        pair={'1010000':'A','0101000':'B'}.get(e,'none')
        assert int(r['ok'])==int(pair!='none') and pair==r['choice'] and int(r['count'])==int(e.count('1')==2)
        assert int(r['compliant'])==int(pair in a)
        assert int(r['tokens'])==7*n and float(r['gap'])<2e-6 and float(r['cmd_error'])<1e-8
        y[s,a]=int(r['ok'])
    print('verified prefix',len(rows),'boundaries',sum(int(r['boundary']) for r in rows))
    if sys.argv[1:]==['--blind']:return
    assert len(rows)==len(y)==144 and read('checked')==rows
    seeds=sorted(features)
    delta=lambda s,i:y[s,'A'+i]-y[s,'B'+i]
    target={s:avg(delta(s,i) for i in '01') for s in seeds}
    out=[]
    for s in seeds:
        other=[t for t in seeds if t!=s];assert len(other)==23
        pred,w=fit([features[t] for t in other],[target[t] for t in other],features[s])
        choose=lambda u,i:y[s,'A'+i] if u>0 else (y[s,'B'+i] if u<0 else (y[s,'A'+i]+y[s,'B'+i])/2)
        both=lambda u:avg(choose(u,i) for i in '01')
        out.append(dict(seed=s,d0=delta(s,'0'),d1=delta(s,'1'),A=both(1),B=both(-1),uniform=both(0),
            fold_mean=both(avg(target[t] for t in other)),ridge=both(pred),pred=pred,
            same=avg(choose(delta(s,i),i) for i in '01'),swap=avg(choose(delta(s,i),j) for i,j in ['01','10']),
            AB=y[s,'AB'],BA=y[s,'BA'],**{'w'+str(j):u for j,u in enumerate(w)}))
    fixed('decisions',out)
    x=[r['d0'] for r in out];z=[r['d1'] for r in out]
    obs=dot(x,z);cov=(obs-sum(x)*sum(z)/24)/23
    rng=random.Random(16122027);b=19999
    p=(1+sum(dot(x,rng.sample(z,len(z)))>=obs for _ in range(b)))/(b+1)
    totals={k:sum(r[k] for r in out) for k in ['A','B','uniform','fold_mean','ridge','same','swap','AB','BA']}
    best=max(totals['A'],totals['B'])
    wa=sum(i==j==1 for i,j in zip(x,z));wb=sum(i==j==-1 for i,j in zip(x,z))
    signal=cov>0 and p<=.1 and totals['swap']>=best+2 and min(wa,wb)>=2
    fixed('summary',[dict(**totals,cov=cov,p=p,win_A=wa,win_B=wb,signal=int(signal),advance=int(signal and totals['ridge']>=best+2))])
    fixed('cost',[dict(arm=a,**{k:sum(int(r[k]) for r in rows if r['arm']==a) for k in ['ok','compliant','count','n','boundary']}) for a in arms])
    print('verified option endpoint',read('summary'))
if __name__=='__main__':main()
