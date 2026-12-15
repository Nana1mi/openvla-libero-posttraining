"""Secondary analysis after the original audit. Run with --budget before evaluation."""
import csv,random,sys,math,hashlib
from collections import Counter
from pathlib import Path
d=Path('outputs/horizon') if Path('outputs/horizon').is_dir() else Path('horizon')
def read(f):
    with (d/f).open(encoding='utf8') as src:return list(csv.DictReader(src))
def write(f,rows):
    p=d/f
    if p.exists():
        assert read(f)==[{k:str(v) for k,v in r.items()} for r in rows]
        return
    with p.open('x',newline='',encoding='utf8') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
methods='neg teach other route d4 ds'.split()
def budget():
    r=read('persist_fit/prefix.csv')
    assert len(r)==128 and sum(int(t['frames']) for t in r)==6600
    files=['isolate_fit','persist_fit','retest_fit']
    updates={t['name']:t for s in files for t in read(s+'/updates.csv') if t['name'][:-2] in methods}
    out=[]
    for f in [0,1]:
        sub=[x for x in r if int(x['fold'])==f]
        assert len(sub)==64
        for m in methods:
            name=f'{m}_{f}';u=updates[name]
            assert int(u['steps'])==64 and int(u['frames'])==sum(int(t['frames']) for t in sub)
            assert 0<float(u['verified_kl'])<=.006001
            def used(x):
                if m=='d4':return float(x['adv'])!=0
                if int(x['y']):return m!='neg'
                return m in ['neg','route','other'] and float(x['adv'])<0
            active=[x for x in sub if used(x)]
            nf=sum(int(t['frames']) for t in active)
            out.append(dict(arm=name,episodes=len(active),layouts=len({x['seed'] for x in active}),success=sum(int(t['y']) for t in active),
                 frames=nf,tokens=nf*7,all_trust_frames=int(u['frames']),steps=64,kl=u['verified_kl'],norm=u['norm'],scale=u['scale'],tv=u['tv']))
    write('isolate_budget.csv',out)
    for x in out:print(x['arm'],x['episodes'],x['frames'],x['layouts'],round(float(x['norm']),4))
def signflip(z):
    counts={0:1}
    for i in z:
        nxt=Counter()
        for k,n in counts.items():
            nxt[k-i]+=n;nxt[k+i]+=n
        counts=nxt
    return sum(n for k,n in counts.items() if abs(k)>=abs(sum(z)))/2**len(z)
def analyze():
    r=read('isolate_eval/episodes.csv')
    assert len(r)==416 and len(read('isolate_eval/pairs.csv'))==210 and len(read('isolate_eval/decode.csv'))==416
    assert len(read('draw_check/isolate_eval_416.csv'))==416
    def value(rows,m):
        target=[t for t in rows if t['arm'].split('_')[0]==m]
        assert len(target)==(1 if m=='base' else 2)
        return sum(int(t['ok']) for t in target)*(2 if m=='base' else 1)
    blocks=[r[j:j+13] for j in range(0,len(r),13)]
    assert len({t[0]['seed'] for t in blocks})==32
    assert all({int(u['task']) for u in t}=={i//8} and len({u['initial'] for u in t})==1 for i,t in enumerate(blocks))
    pairs='ds-base teach-base teach-ds neg-base route-neg route-teach route-other route-d4 route-ds'.split()
    tests={s:{s.split('-')[0]:1,s.split('-')[1]:-1} for s in pairs}
    tests['interaction']=dict(route=1,neg=-1,teach=-1,base=1)
    report=[]
    for name,coef in tests.items():
        v=[sum(c*value(b,m) for m,c in coef.items()) for b in blocks]
        rng=random.Random(14122026)
        boots=sorted(sum(sum(rng.choices(v[i:i+8],k=8)) for i in range(0,32,8))/64 for _ in range(20000))
        p=signflip(v)
        if name!='interaction':
            a,b=name.split('-')
            ref,=[q for q in read('isolate_eval/pairs.csv') if q['task']=='-1' and q['method']==a and q['reference']==b]
            assert float(ref['p_signflip'])==p and float(ref['delta'])==sum(v)/64
        report.append(dict(contrast=name,delta=sum(v)/64,low=boots[499],high=boots[19499],p_signflip=p if name!='interaction' else '',secondary_holm=''))
    ordered=sorted([x for x in report if x['contrast'] not in ['route-neg','interaction']],key=lambda x:x['p_signflip'])
    bound=0
    for i,x in enumerate(ordered):
        bound=max(bound,min(1,(len(ordered)-i)*x['p_signflip']));x['secondary_holm']=bound
    write('isolate_contrasts.csv',report)
    for x in report:print(x)
if __name__=='__main__':
    assert sys.argv[1:] in (['--budget'],['--final'])
    assert signflip([2]*32)==2**-31 and signflip([0]*32)==1 and signflip([2,-1,1])==.75
    budget()
    if sys.argv[1:]==['--final']:analyze()
