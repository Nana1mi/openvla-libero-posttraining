"""Independent endpoint check and frozen-success decomposition. No partial outcome reads."""
import sys,math,csv,statistics
from pathlib import Path
home=Path(__file__).resolve().parent
names=['base','sft','grpo','sdpo','route','srpo']
def read(p):
    with p.open(encoding='utf8') as f:return list(csv.DictReader(f))
def save(p,a):
    assert a
    if p.exists():
        assert read(p)==[{k:str(v) for k,v in r.items()} for r in a]
        return
    with p.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(a[0]),lineterminator='\n')
        w.writeheader();w.writerows(a)
def endpoint(root):
    ep=read(root/'episodes.csv');checked=read(root/'checked_192.csv');plan=read(root/'plan.csv')
    assert len(ep)==len(checked)==len(plan)==192
    clean={};meta={};table={};items=[]
    for r,c,p in zip(ep,checked,plan):
        assert all(r[k]==v for k,v in p.items())
        assert c['sha256']==r['sha256'] and int(c['tokens'])==7*int(r['n']) and float(c['cmd_error'])<1.e-8
        if 'gap' in c:assert float(c['gap'])<2e-6 and float(c['lp_err'])<1.e-5 and float(c['h_err'])<1.e-5
        sig=(r['initial'],r['image'],r['noise'],r['task'])
        s=r['seed'];assert meta.setdefault(s,sig)==sig
        table[s,r['arm']]=int(r['ok'])
    assert len(table)==192 and len(meta)==32 and len(set(r[0] for r in meta.values()))==32
    su=read(root/'summary.csv');pa=read(root/'pairs.csv')
    assert len(su)==30 and len(pa)==75
    for g in ['all','0','1','2','3']:
        seeds=[s for s in meta if g in ('all',meta[s][3])]
        assert len(seeds)==(32 if g=='all' else 8)
        for a in names:
            win=[s for s in seeds if table[s,'base']]
            loss=[s for s in seeds if not table[s,'base']]
            n=sum(table[s,a] for s in seeds)
            r,=[r for r in su if r['arm']==a and r['group']==g]
            assert n==int(r['success']) and len(seeds)==int(r['n'])
            items.append(dict(group=g,arm=a,n=len(seeds),success=n,base_ok=len(win),kept=sum(table[s,a] for s in win),
                base_fail=len(loss),new=sum(table[s,a] for s in loss)))
        for a in names:
            for b in names[:names.index(a)]:
                v=[table[s,a]-table[s,b] for s in seeds]
                x=v.count(1);y=v.count(-1);m=x+y
                pair,=[r for r in pa if r['group']==g and r['contrast']==a+'-'+b]
                assert (x,y,len(v)-m)==tuple(int(pair[k]) for k in ('wins','losses','ties'))
                assert sum(v)/len(v)==float(pair['delta'])
                assert min(1,2*sum(math.comb(m,i) for i in range(min(x,y)+1))/(2**m))==float(pair['p'])
                clean[g,a,b]=sum(v)
    save(root/'by_base.csv',items)
    print('paired panel',root.name,[(r['arm'],r['success'],r['kept'],r['new']) for r in items[:6]])
    print('F-C task nets',[clean[g,'srpo','grpo'] for g in '0123'])
    return clean,set(x[0] for x in meta.values())
if __name__=='__main__':
    first,used=endpoint(home/'original_eval')
    if sys.argv[1:]==['--second']:
        sec,new=endpoint(home/'online2'/'eval')
        assert not used&new
        print('advance to independent seeds',sec['all','srpo','grpo']>=4 and all(sec['all','srpo',a]>0 for a in ('base','sft','sdpo')) and sum(sec[g,'srpo','grpo']>0 for g in '0123')>=2)
