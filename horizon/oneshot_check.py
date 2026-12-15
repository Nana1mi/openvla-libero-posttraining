"""Independent standard-library audit of A-G. Only complete panels are scored."""
from pathlib import Path
import csv,hashlib,math,sys,statistics
d=Path(__file__).resolve().parent/'oneshot'
base={'C':'A','D':'A','E':'B','F':'B','G':'S'}
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(name):
    with (d/(name+'.csv')).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def one(name):
    r,=rows(name);return r
def fixed(name,items):
    f=d/(name+'.csv')
    if not f.exists():
        tmp=f.with_suffix('.writing')
        with tmp.open('x',newline='',encoding='utf8') as h:
            w=csv.DictWriter(h,fieldnames=list(items[0]),lineterminator='\n');w.writeheader();w.writerows(items)
        tmp.rename(f)
    assert rows(name)==[{k:str(v) for k,v in q.items()} for q in items]
def checkpoint(a):
    q=one(a+'/checkpoint')
    assert q['label']==a and q['sha256']==sha(d/a/'weights.pt') and q['trace']==sha(d/a/'trace.csv')
    return q
def plan():
    demo=one('demo')
    assert demo['sha256']=='3c0151c092012f5c835a3e0a03aa3f489eed96a49972d502e2508faf4fdefca7'
    assert demo['steps']=='388' and demo['aligned']=='387' and demo['terminal']=='1'
    assert len(rows('model'))==4
    train=rows('plan')[:64];hold=rows('plan')[64:]
    assert len(train)==64 and len(hold)==24
    start={}
    for i,q in enumerate(train+hold):
        s=191100+(i//32)*100+(i%32)//8 if i<64 else 192100+i-64
        j=i%8 if i<64 else 0
        assert int(q['seed'])==s and int(q['rep'])==j and int(q['noise'])==100*s+(j if i<64 else 91)
        assert q['stage']==('pool' if i<64 else 'eval') and int(q['round'])==(i//32+1 if i<64 else 0)
        assert start.setdefault(s,q['start'])==q['start']
    assert len(start)==len(set(start.values()))==32
def init():
    a=checkpoint('A')
    assert a['parent']==sha(d/'model.csv') and a['delta']==hashlib.sha256(bytes(256*4096*4)).hexdigest()
    for b in 'BS':
        st=checkpoint(b);info=one(b+'/init');trace=rows(b+'/trace')
        assert st['parent']==a['sha256'] and st['delta']==st['ema']!=a['delta']
        assert info['expert']==str(int(b=='S')) and info['demo']==one('demo')['sha256']
        assert info['prefix']==('policy' if b=='B' else 'expert')
        assert (info['labels_hash']==one('demo')['sft_labels'])==(b=='S')
        assert len(trace)==11 and float(trace[-1]['norm'])>0
        assert 0<=float(info['resampled_H'])<=math.log(256)+1e-5
        for i,t in enumerate(trace):
            assert int(t['step'])==i and int(t['frames'])==387 and math.isfinite(float(t['loss']))
            assert float(t['kl'])>=-1e-6
            if b=='B':assert abs(float(t['loss'])-float(t['H']))<2e-6
    assert len({checkpoint(b)['delta'] for b in 'ABS'})==3

def episodes(tag,label,round_no):
    p=[r for r in rows('plan') if int(r['round'])==round_no]
    data=rows(tag+'/episodes')
    assert data==rows(tag+'/checked') and len(data)==len(p)
    st=checkpoint(label)
    for q,x in zip(data,p):
        assert all(q[k]==v for k,v in x.items()) and q['initial']==q['start']
        assert q['label']==label and q['policy']==st['sha256']
        n=int(q['n']);y=int(q['ok'])
        assert y in (0,1) and 0<n<=520 and (y or n==520) and int(q['tokens'])==7*n
        assert float(q['cmd_error'])<1e-8 and float(q['gap'])<2e-6 and float(q['reconstruction'])<1e-4
        assert math.isfinite(float(q['kl'])) and 0<=float(q['H'])<=math.log(256)+1e-5
    return data

def online(a,k):
    label=a+str(k);prev=base[a] if k==1 else a+'1';tag='p'+str(k)+(prev if k==1 else a)
    data=episodes(tag,prev,k);st=checkpoint(label);old=checkpoint(prev)
    route=rows(label+'/routes');ln=one(label+'/lineage');trace=rows(label+'/trace')
    assert ln['parent']==old['sha256']==st['parent'] and ln['start']==old['delta'] and ln['ema_start']==old['ema']
    assert ln['source']==prev and ln['pool']==tag and ln['data']==sha(d/tag/'episodes.csv')
    srpo=a in 'DFG'
    assert ln['algo']==('srpo' if srpo else 'grpo') and len(route)==32 and len(trace)==10
    wins=[];kd=active=total=peers=fallback=0;teachers={};groups=[]
    for i in range(0,32,8):
        g=data[i:i+8];y=[int(r['ok']) for r in g];m=sum(y);wins.append(m)
        assert len({r['image'] for r in g})==1
        groups.append(dict(label=label,seed=g[0]['seed'],success=m,all_fail=int(m==0),all_win=int(m==8),
            mixed=int(0<m<8),failure_with_peer=8-m if m else 0,available_successes=m*(8-m)))
        for j,x in enumerate(g):
            q=route[i+j];nt=int(x['tokens']);total+=nt
            assert all(x[t]==q[t] for t in ('seed','rep','ok','n')) and q['student']==x['sha256']
            peer=next((l for l in range(8) if y[l] and l!=j),-1)
            dmask=not y[j] and m>0
            assert int(q['sibling'])==peer and int(q['wins'])==m and int(q['available'])==int(peer>=0)
            assert abs(float(q['adv'])-(y[j]-m/8)/(statistics.stdev(y)+1e-6))<1e-8
            assert int(q['sdpo'])==int(dmask) and int(q['grpo'])==int(not dmask)
            assert int(q['fallback'])==int(m==0)
            assert q['teacher']==(g[peer]['sha256'] if dmask else '')
            if m==0:fallback+=1
            if 0<m<8:active+=nt
            if dmask:
                peers+=1
                if srpo:
                    kd+=nt;teachers[x['sha256']]=(q['teacher'],int(x['n']))
    assert int(ln['teacher_frames'])*7==kd
    if kd:
        used=rows(label+'/teachers')
        assert len(used)==len(teachers)
        for v in used:
            assert teachers.pop(v['student'])==(v['teacher'],int(v['frames']))
            assert int(v['soup'])+int(v['sauce'])==int(v['frames'])
        assert not teachers
    for i,v in enumerate(trace):
        assert int(v['tokens'])==total and int(v['sdpo'])==kd and int(v['grpo'])==total-kd
        assert int(v['effective'])==active and int(v['step'])==i+1
        assert int(v['actual'])==int(old['step'])+(i+1 if active else 0)
        assert abs(float(v['lr'])-5e-6*min(1,(10*(k-1)+i+1)/10))<1e-12
        if kd:assert abs(float(v['weight'])-1)<2e-6 and 0<=float(v['teacher_H'])<=math.log(256)+1e-5
        assert all(math.isfinite(float(v[key])) for key in ('kl','norm','update','js','pg','H'))
    assert trace[-1]['actual']==st['step']
    if not active:assert st['delta']==old['delta'] and st['ema']==old['ema']
    return groups,dict(label=label,pool=tag,starts=4,wins=sum(wins),all_fail=wins.count(0),all_win=wins.count(8),
        mixed=4-wins.count(0)-wins.count(8),failures=32-sum(wins),with_peer=peers,no_peer=fallback,
        srpo_fallback=fallback if srpo else 0,peer_coverage=peers/(32-sum(wins)) if sum(wins)<32 else '',
        tokens=total,active=active,coverage=active/total,grpo=total-kd,sdpo=kd,
        steps=total//7,actual_updates=int(st['step'])-int(old['step']),kl=trace[-1]['kl'],change=trace[-1]['update'],
        H=trace[-1]['H'],teacher_H=trace[-1]['teacher_H'],teacher_seconds=ln['teacher_seconds'])

def compare(tag,x,y):
    diff=[i-j for i,j in zip(x,y)];w=diff.count(1);l=diff.count(-1)
    p=min(1.,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
    return dict(contrast=tag,wins=w,losses=l,ties=diff.count(0),net=w-l,delta=(w-l)/len(x),p=p)
def panel(k):
    summary=[];signals=[];group_rows=[];pairs=[];ys={};seen={};decisions=[]
    for j in range(k+1):
        arms=list('ABS') if j==0 else [a+str(j) for a in 'CDEFG']
        for b in arms:
            if j:
                gs,q=online(b[0],j);group_rows.extend(gs);signals.append(q)
            data=episodes('eval_'+b,b,0)
            for u in data:assert seen.setdefault(u['seed'],u['image'])==u['image']
            y=ys[b]=[int(r['ok']) for r in data];steps=sum(int(r['n']) for r in data)
            avg=lambda key:sum(float(r[key])*int(r['n']) for r in data)/steps
            summary.append(dict(label=b,n=len(y),success=sum(y),steps=steps,H=avg('H'),kl=avg('kl'),
                boundaries=sum(int(r['boundary']) for r in data),weights=checkpoint(b)['sha256']))
        if not j:
            for a in 'BS':pairs.append(compare(a+'-A',ys[a],ys['A']))
        else:
            f='F'+str(j)
            for a in ['A','B','C'+str(j),'D'+str(j),'E'+str(j),'G'+str(j)]:
                pairs.append(compare(f+'-'+a,ys[f],ys[a]))
            contrasts=[v-w-x+y for v,w,x,y in zip(*(ys[a+str(j)] for a in 'FEDC'))]
            decisions.append(dict(round=j,interaction_net=sum(contrasts),interaction=sum(contrasts)/24))
    out='round'+str(k)+'_'
    fixed(out+'summary',summary);fixed(out+'pairs',pairs)
    if k:
        fixed(out+'signals',signals);fixed(out+'groups',group_rows);fixed(out+'interaction',decisions)
    if k==2:
        tests={v['contrast']:v for v in pairs}
        b=tests['F2-A'];advance=tests['F1-A']['net']>0 and b['net']>=4 and b['p']<=.10
        fixed('decision',[dict(advance=int(advance),primary='F2-A',net=b['net'],p=b['p'])])
    print('verified complete panel',k,len(summary)*24,'held-out episodes')

if __name__=='__main__':
    plan()
    if sys.argv[1:]==['--plan']:print('verified locked plan')
    else:
        init()
        if sys.argv[1:]==['--init']:print('verified one-demonstration checkpoints')
        else:
            assert sys.argv[1]=='--round' and sys.argv[2] in '012'
            panel(int(sys.argv[2]))
