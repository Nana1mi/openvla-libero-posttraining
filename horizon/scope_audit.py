"""Independent CPU event and prompt checks for the frozen short-horizon pilot.
Run from the remote project root. Never write to the rollout directory.
"""
from pathlib import Path
import csv, hashlib, itertools, math, os, sys
import numpy as np
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
d=Path('horizon/scope_eval')
report=Path('horizon/scope_review')
arms=('onlyA','onlyB','beforeA','beforeB','afterA','afterB','guardA','guardB')
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def retain(f,rows):
    p=report/f
    if not p.exists():
        report.mkdir(exist_ok=True)
        tmp=p.with_suffix('.tmp')
        with tmp.open('x',newline='') as sink:
            w=csv.DictWriter(sink,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        tmp.replace(p)
    assert read(p)==[{k:str(x) for k,x in r.items()} for r in rows]
    print(f,len(rows),sha(p))
def plan():
    rows=read(d/'plan.csv')
    assert sha(d/'plan.csv')=='01dda984a77f32957af7f16b75cfd058ea32a650d8041ab03c42e12d80aaaeb4'
    assert sha(d/'sources.csv')=='7acd628e8b396fdfde3741a822ec56a3685665b01329b8691b4dacd383bce17f'
    for t in read(d/'sources.csv'):assert sha(Path(t['path']))==t['sha256']
    assert [(int(r['task']),r['arm'],int(r['seed'])) for r in rows]==[(k,m,start+j) for k,start in [(2,118300),(3,118400)] for m in arms for j in range(8)]
    for r in rows:
        k=int(r['task']);m=r['arm'];s=r['text']
        a='put the white mug on the '+('left plate' if k==2 else 'plate')
        b='put the yellow and white mug on the right plate' if k==2 else 'put the chocolate pudding to the right of the plate'
        first,last=(a,b) if m[-1]=='A' else (b,a)
        if m.startswith('only'):assert s==first
        if m.startswith('before'):assert s.split(' before you ')==[first,last]
        if m.startswith('after'):assert s.split(' after you ')==[last,first]
        if m.startswith('guard'):
            noun=last[4:].split(' on ')[0].split(' to ')[0]
            assert s.split(' without touching ')==[first,noun+', then '+last]
    return rows
def prompts(rows):
    from transformers import LlamaTokenizerFast
    tok=LlamaTokenizerFast.from_pretrained(Path('native/model'))
    table={}
    for r in rows:
        key=(r['task'],r['arm'])
        if key in table:continue
        prompt='In: What action should the robot take to '+r['text']+'?\nOut:'
        z=tok(prompt,return_tensors='pt').input_ids.numpy()[0].tolist()
        if z[-1]!=29871:z.append(29871)
        assert len(z)>2 and z[0]==1 and len(z)<512
        table[key]=tuple(z)
    assert len(set(table.values()))==len(table)==16
    return table
def measure(m,c,z,p):
    # State machine consumes the post-action observation once per control step.
    n=len(c);assert c.shape==p.shape==(n,2) and z.shape==(n+1,2,3)
    assert np.isin(c,[0,1]).all() and np.isin(p,[0,1]).all() and np.isfinite(z).all()
    goal=int(m[-1]=='B');r={};verdict='unknown'
    for t in range(n):
        if verdict=='unknown':
            correct=bool(p[t,goal]);forbidden=bool(c[t,1-goal])
            if correct and forbidden:verdict='tie'
            elif correct:verdict='met'
            elif forbidden:verdict='violation'
        for name,j in [('goal',goal),('other',1-goal)]:
            if c[t,j]:r.setdefault('c_'+name,t+1)
            if p[t,j]:r.setdefault('p_'+name,t+1)
            if math.dist(z[t+1,j],z[0,j])>=.05:r.setdefault('m_'+name,t+1)
    for prefix,field in [('c','contact_first'),('p','placed_first'),('m','moved_first')]:
        g=r.setdefault(prefix+'_goal',0);o=r.setdefault(prefix+'_other',0)
        r[field]=int((g or n+1)<(o or n+1))
    r['strict']=verdict
    return r
def contrast(a,b):
    assert set(a)==set(b) and len(a)>0
    v=[a[k]-b[k] for k in sorted(a)]
    discord=sum(abs(x) for x in v)
    assert discord<=16
    p=sum(abs(sum(bits))>=abs(sum(v)) for bits in itertools.product((-1,1),repeat=discord))/2**discord
    return dict(n=len(a),wins=v.count(1),losses=v.count(-1),ties=v.count(0),delta=sum(v)/len(v),p=p)
def tests():
    from scope_eval import measure as original
    z=np.zeros((4,2,3));z[1,0,0]=.05;z[2,1,1]=.051;z[3,0,0]=.049
    count=0
    for x in itertools.product((0,1),repeat=12):
        c=np.array(x[:6]).reshape(3,2);p=np.array(x[6:]).reshape(3,2)
        for m in ('guardA','guardB'):
            assert measure(m,c,z,p)==original(m,c,z,p)
            count+=1
    p=np.array([[0,1],[0,1],[1,1]])
    c=np.array([[0,0],[1,0],[1,0]])
    assert measure('guardB',c,z,p)['strict']=='met'
    assert measure('guardB',c,z,p*0)['strict']=='violation'
    assert measure('guardB',c*0,z,p*0)['strict']=='unknown'
    assert measure('guardB',c[::-1],z,p)['strict']=='tie'
    assert measure('guardB',c,z,p)['m_other']==1
    assert contrast({i:1 for i in range(16)},{i:0 for i in range(16)})['p']==2**-15
    assert contrast({0:1},{0:1})['p']==1
    for fault in ('bad_pose','bad_bit','short'):
        ca=c.copy();za=z.copy()
        if fault=='bad_pose':za[1,1,2]=np.nan
        if fault=='bad_bit':ca[0,1]=2
        if fault=='short':za=za[:-1]
        try:measure('guardB',ca,za,p)
        except AssertionError:pass
        else:raise ValueError(fault)
    print('binary cases',count,'and boundary/integrity tests passed')
def manifest(rows,tok):
    art=[Path('native/model')/s for s in ['tokenizer.json','tokenizer_config.json','special_tokens_map.json','added_tokens.json']]
    retain('input_hashes.csv',[dict(path=str(p),digest=sha(p)) for p in [Path('horizon/scope_audit.py'),d/'plan.csv',d/'sources.csv']+art])
    retain('prompt_ids.csv',[dict(task=k,arm=m,length=len(v),ids=' '.join(map(str,v))) for (k,m),v in tok.items()])
def audit(rows,tok,expected):
    assert 8<=expected<=128 and expected%8==0
    table=d/'episodes.csv';h=sha(table);episodes=read(table)
    assert len(episodes)==expected
    checked=d/f'checked_{expected}.csv'
    checks=read(checked);assert len(checks)==expected
    if expected==128:
        assert {p.name for p in (d/'raw').iterdir()}=={r['seed']+'_'+r['arm']+'.npz' for r in rows}
    byseed={};ret=[];prefixes={};rawhash=set()
    for spec,r,ck in zip(rows[:expected],episodes,checks,strict=True):
        k,s,m=(r[t] for t in ('task','seed','arm'));n=int(r['n']);key=(k,m)
        assert (k,s,m)==tuple(spec[t] for t in ('task','seed','arm'))
        assert (ck['seed'],ck['arm'])==(s,m) and int(ck['tokens'])==7*n and float(ck['cmd_error'])<1e-8
        assert float(ck['max_cdf_gap'])<2e-6
        f=d/'raw'/(s+'_'+m+'.npz')
        assert sha(f)==r['sha256'] and r['sha256'] not in rawhash
        rawhash.add(r['sha256'])
        with np.load(f,allow_pickle=False) as x:
            assert all(str(x[t])==spec[t] for t in ('task','seed','arm','text'))
            assert x['prompt'].shape==(1,len(tok[key])) and tuple(x['prompt'][0])==tok[key]
            assert 0<n<=192 and x['actions'].shape==x['ids'].shape==(n,7)
            np.testing.assert_array_equal(x['u'],np.random.default_rng(int(s)*100).random((n,7)))
            p=x['post'];z=x['positions'];c=x['contact'];a=x['actions'];im=x['imagesha'];st=x['states']
            assert str(x['initial'])==r['initial'] and hashlib.sha256(z[0].tobytes()).hexdigest()==r['layout']
            assert not x['pre'][0].any() and np.array_equal(x['pre'][1:],p[:-1])
            assert (n==192 or p[-1].all()) and not p[:-1].all(1).any()
            assert n==len(p)==len(st)==len(im) and np.isfinite(st).all() and np.isfinite(a).all()
            v=measure(m,c,z,p)
            assert all(str(value)==r[t] for t,value in v.items())
            assert byseed.setdefault(s,(r['initial'],r['layout']))==(r['initial'],r['layout'])
            if s not in prefixes:prefixes[s]=(a,im,st,z,c,p)
            b,img,state,pos,ct,pl=prefixes[s]
            same=0
            while same<min(len(a),len(b)) and np.array_equal(a[same],b[same]):same+=1
            stop=min(min(len(a),len(b)),same+1)
            assert int(ck['states'])==stop
            assert np.array_equal(im[:stop],img[:stop]) and np.array_equal(st[:stop],state[:stop])
            assert np.array_equal(z[:same+1],pos[:same+1])
            assert np.array_equal(c[:same],ct[:same]) and np.array_equal(p[:same],pl[:same])
            ret.append(dict(task=k,seed=s,arm=m,n=n,raw_sha=r['sha256'],prompt_n=len(tok[key]),shared_steps=same,**v))
    assert len({v[0] for v in byseed.values()})==len({v[1] for v in byseed.values()})==len(byseed)
    assert sha(table)==h
    retain(f'events_{expected}.csv',ret)
    print('checked',expected,'segments',sum(r['n'] for r in ret),'steps',len(byseed),'layouts',h)
    if expected==128:final(ret)
def final(records):
    assert len(records)==128
    sums=read(d/'summary.csv');pairs=read(d/'pairs.csv')
    assert len(sums)==24 and len(pairs)==3
    results=[];guard_bad=0
    for task in ('all','2','3'):
        part=[x for x in records if task=='all' or x['task']==task]
        for m in arms:
            z=[x for x in part if x['arm']==m]
            r,=[s for s in sums if s['arm']==m and s['task']==task]
            assert len(z)==int(r['n'])==(16 if task=='all' else 8)
            for field in ('contact_first','moved_first','placed_first'):
                assert sum(x[field] for x in z)==int(r[field])
            for v in ('met','tie','violation','unknown'):
                assert sum(x['strict']==v for x in z)==int(r[v])
        def values(arm):return {r['seed']:r['contact_first'] for r in part if r['arm']==arm}
        a,b=values('onlyB'),values('guardB');primary=contrast(a,b)
        old,=[p for p in pairs if p['task']==task]
        assert all(float(old[k])==v for k,v in primary.items())
        bad=sum(x['strict']=='violation' and x['arm']=='guardB' for x in part)
        results.append(dict(task=task,onlyB=sum(a.values()),guardB=sum(b.values()),violations=bad,**primary))
    overall=results[0]
    screen=overall['onlyB']>=12 and overall['delta']>=.25 and all(x['delta']>0 for x in results[1:]) and overall['violations']>0
    retain('primary.csv',results)
    print('paired results',results,'screen (observed strict violation required)',screen)
if __name__=='__main__':
    assert sys.argv[1:]==['--test'] or (len(sys.argv)==3 and sys.argv[1]=='--verify')
    rows=plan();tok=prompts(rows)
    if sys.argv[1]=='--test':tests()
    manifest(rows,tok)
    if sys.argv[1]=='--verify':audit(rows,tok,int(sys.argv[2]))
