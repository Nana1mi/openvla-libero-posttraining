"""Independent rule and support checks. Refuse to score partial runs."""
import csv,sys,itertools,math
from pathlib import Path
root=Path(__file__).resolve().parent/'binding'
def read(n):
    with (root/(n+'.csv')).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def fixed(n,r):
    p=root/(n+'.csv')
    if not p.exists():
        with p.with_suffix('.tmp').open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=list(r[0]),lineterminator='\n');w.writeheader();w.writerows(r)
        p.with_suffix('.tmp').replace(p)
    assert read(n)==[{k:str(v) for k,v in a.items()} for a in r]
def main():
    v=read('candidates');p=read('plan');modes=['choice','pair','direct']
    assert len(v)==len({r['seed'] for r in v})==24
    n=min([8]+[sum(r['why']=='ready' and r['a']==a for r in v) for a in '01'])
    assert n>=6 and len(p)==12*n
    seeds=[]
    for a in '01':
        rows=sorted([r for r in v if r['a']==a and r['why']=='ready'],key=lambda r:r['seed'])[:n]
        for r in rows:
            q=[t for t in p if t['seed']==r['seed']];seeds.append(r['seed'])
            assert len(q)==6 and {(t['mode'],t['x']) for t in q}==set(itertools.product(modes,'01'))
            assert all(t[k]==r[k] for k in r for t in q) and len({t['noise'] for t in q})==1
            assert len({tuple(sorted(t['text'].split())) for t in q if t['mode']=='choice'})==1
            assert all(int(t['target'])==(2 if a==t['x'] else 3) for t in q)
    assert len({r['start'] for r in p})==len(seeds)==2*n
    if sys.argv[1:]==['--plan']:print('verified',len(p),'planned');return
    ep=read('episodes');assert ep==read('checked') and len(ep)==len(p)
    for r,t in zip(ep,p):
        assert all(r[k]==t[k] for k in t)
        b=r['end'];a=int(r['a']);j=int(r['target'])
        assert len(b)==7 and set(b)<=set('01')
        assert int(r['count'])==(b[a]=='1' and b.count('1')==2)
        assert int(r['ok'])==(r['count']=='1' and b[j]=='1')
        assert int(r['lost'])==(b[a]=='0') and int(r['timeout'])==(b[a]=='1' and b.count('1')==1)
        assert 1<=int(r['n'])<=224 and (not int(r['timeout']) or r['n']=='224')
        assert 7*int(r['n'])==int(r['tokens']) and float(r['gap'])<2e-6 and float(r['cmd_error'])<1e-8
    pairs=[]
    for s in seeds:
        h={(r['mode'],r['x']):r for r in ep if r['seed']==s}
        row=dict(seed=s,a=h['pair','0']['a'])
        for m in modes:
            u,vv=[h[m,x] for x in '01']
            row[m]=int(u['ok']=='1' and vv['ok']=='1')
        pairs.append(row)
    fixed('joint',pairs);out=[]
    for g in ['all','0','1']:
        for m in modes:
            w=[r for r in ep if r['mode']==m and g in ('all',r['a'])]
            z=[r for r in pairs if g in ('all',r['a'])]
            delta=[r[m]-r['choice'] for r in z];d=delta.count(1)+delta.count(-1)
            pr=min(1.,2*sum(math.comb(d,i) for i in range(min(delta.count(1),delta.count(-1))+1))/2**d)
            out.append(dict(group=g,mode=m,starts=len(z),joint=sum(r[m] for r in z),correct_N=sum(int(r['ok']) for r in w if r['x']=='0'),
                correct_X=sum(int(r['ok']) for r in w if r['x']=='1'),wrong=sum(int(r['count'])-int(r['ok']) for r in w),
                lost=sum(int(r['lost']) for r in w),timeout=sum(int(r['timeout']) for r in w),
                wins=delta.count(1),losses=delta.count(-1),exact_p=pr))
    fixed('summary',out)
    print('verified binding endpoint',len(ep),'steps',sum(int(r['n']) for r in ep),'prefix',sum(int(r['t']) for r in ep),'boundaries',sum(int(r['boundary']) for r in ep))
if __name__=='__main__':main()
