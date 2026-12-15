"""Original SRPO sibling construction. One scoring context per student observation, not time alignment."""
from original_pool import root as pool, fixed, read, save,sha,tasks,uuid
from pathlib import Path
import time,sys,os,numpy as np,hashlib
root=Path('horizon/original_teacher')
def words(k):
    s=tasks[k][1]
    if k<2:
        a,b=s.rsplit(' and ',1);assert b=='close it'
        return a,('close the bottom drawer of the cabinet','close the microwave')[k]
    a,b=s.split(' and put the ',1)
    return a,'put the '+b
def question(k,j):
    return tasks[k][1]+'; next '+words(k)[j]
def history(k,post):
    assert post[-1].all()
    times=[int(np.flatnonzero(post[:,j]==0)[-1]+1) if (post[:,j]==0).any() else 0 for j in (0,1)]
    tie=[1,0] if k==0 else [0,1]
    order=sorted(tie,key=lambda j:times[j])
    return tie.index(order[0]),int(times[0]==times[1])
def mode(k,first,pre):
    assert not pre.all(1).any()
    j=1-first if k==0 else first
    return np.where(pre[:,j]==1,1-first,first).astype(np.int8)
def group(y):
    y=np.array(y,dtype=float);assert len(y)==8 and np.isin(y,[0,1]).all()
    adv=(y-y.mean())/(y.std(ddof=1)+1.e-6)
    out=[]
    for j,c in enumerate(y):
        sib=next((i for i,v in enumerate(y) if v and i!=j),-1)
        out.append((float(adv[j]),sib,int(c==0 and sib>=0)))
    return out
def prepare():
    root.mkdir(exist_ok=True)
    files=[pool/f for f in ('episodes.csv','checked_32.csv','source.csv')]+[Path('horizon')/f for f in ('original_teacher.py','queue_original.sh','original_protocol.md')]
    for r in read(pool/'source.csv'):assert sha(Path(r['path']))==r['sha256']
    fixed(root/'source.csv',[dict(path=str(f),sha256=sha(f)) for f in files])
    rows=read(pool/'episodes.csv');assert len(rows)==32
    out=[]
    for k in range(4):
        s=rows[k*8:k*8+8];assert len({r['initial'] for r in s})==1
        succ={};y=[int(r['ok']) for r in s]
        for j,r in enumerate(s):
            assert int(r['rep'])==j and int(r['task'])==k and sha(Path(r['file']))==r['sha256']
            if y[j]:
                with np.load(r['file'],allow_pickle=False) as x:succ[j]=history(k,x['post'])
        for j,(adv,sib,d) in enumerate(group(y)):
            r=s[j];first,tie=succ.get(sib,(-1,0))
            common=dict(task=k,seed=r['seed'],rep=j,n=int(r['n']),ok=y[j],wins=sum(y),adv=adv,sibling=sib,first=first,tie=tie,available=int(sib>=0),sdpo=d,grpo=1-d,fallback=int(not y[j] and sib<0),student=r['sha256'],teacher=s[sib]['sha256'] if sib>=0 else '')
            with np.load(r['file'],allow_pickle=False) as x:
                pre=x['pre'];assert len(pre)==common['n']
                m=mode(k,first,pre) if sib>=0 else np.full(len(pre),-1)
                alternatives={a for i,(a,t) in succ.items() if i!=j}
                diff=int((m!=mode(k,1-first,pre)).sum()) if len(alternatives)==2 else 0
                out.append(dict(**common,sub0=int((m==0).sum()),sub1=int((m==1).sum()),orders=len(alternatives),alternative_frames=diff))
    fixed(root/'routes.csv',out)
    fixed(root/'prompts.csv',[dict(task=k,sub=j,teacher=question(k,j),student=tasks[k][1]) for k in range(4) for j in (0,1)])
    print('verified routing',sha(root/'routes.csv'),sum(r['sdpo'] for r in out),'failed with sibling',flush=True)
    return read(root/'routes.csv')
def path(r):return root/(r['seed']+'_'+r['rep']+'.npz')
def features(pi,imgs,ids,t):
    import torch
    with torch.no_grad():
        emb=pi.embed(pi.pixels(imgs),pi.prompt(t))
        prefix=pi.lm.model.embed_tokens(torch.as_tensor(ids[:,:6].copy(),device='cuda').long())
        h=pi.lm.model(inputs_embeds=torch.cat([emb,prefix],1),use_cache=False,return_dict=True).last_hidden_state[:,-7:]
        logits=pi.lm.lm_head(h)[:,:,31744:32000].float()
        return h.half().cpu().numpy(),logits.half().cpu().numpy()
def one(pi,r):
    k=int(r['task']);s=int(r['seed']);j=int(r['rep']);p=path(r)
    f=pool/'raw'/f'{s}_{j}.npz';assert sha(f)==r['student']
    with np.load(f,allow_pickle=False) as x:
        ids=x['ids'];images=x['rgb'];hashes=x['imagesha'];m=mode(k,int(r['first']),x['pre'])
    n=len(m);assert n==int(r['n']) and r['available']=='1'
    assert np.array_equal(hashes,np.array([hashlib.sha256(i.tobytes()).hexdigest() for i in images]))
    h=np.empty((n,7,4096),np.float16);z=np.empty((n,7,256),np.float16)
    t0=time.monotonic()
    for sub in (0,1):
        ix=np.flatnonzero(m==sub)
        for start in range(0,len(ix),12):
            ii=ix[start:start+12]
            h[ii],z[ii]=features(pi,images[ii],ids[ii],question(k,sub))
    cost=time.monotonic()-t0
    tmp=p.with_suffix('.part.npz');assert not tmp.exists() and not p.exists()
    np.savez(tmp,h=h,z=z,m=m,ids=ids,hashes=hashes,student=r['student'],teacher=r['teacher'],seconds=cost)
    tmp.replace(p)
def verify(r):
    p=path(r);f=pool/'raw'/(r['seed']+'_'+r['rep']+'.npz');n=int(r['n'])
    with np.load(p,allow_pickle=False) as z,np.load(f,allow_pickle=False) as x:
        assert str(z['student'])==r['student']!=r['teacher']==str(z['teacher'])
        assert np.array_equal(z['ids'],x['ids']) and np.array_equal(z['hashes'],x['imagesha'])
        assert np.array_equal(z['m'],mode(int(r['task']),int(r['first']),x['pre']))
        for key,w in [('h',4096),('z',256)]:
            a=z[key];assert a.shape==(n,7,w) and np.isfinite(a).all()
        return dict(seed=r['seed'],rep=r['rep'],file=str(p),frames=n,sdpo=r['sdpo'],seconds=float(z['seconds']),sha256=sha(p))
def main(rows,run):
    todo=[r for r in rows if r['available']=='1'];index=root/'cache.csv';old=read(index) if index.exists() else [];out=[]
    if run:
        assert os.environ['CUDA_VISIBLE_DEVICES']==uuid
        from collect import Native
        pi=Native()
    for i,r in enumerate(todo):
        if not path(r).exists():
            assert run and i>=len(old);one(pi,r)
        row=verify(r);out.append(row)
        if i<len(old):assert old[i]=={k:str(v) for k,v in row.items()}
        else:
            assert run;save(index,out)
        print('verified teacher',i+1,len(todo),row['frames'],round(row['seconds'],2),flush=True)
    assert len(out)==len(todo) and len(old)<=len(out) and set(root.glob('*.npz'))=={path(r) for r in todo}
    if not todo:
        if not index.exists():index.write_text('seed,rep,file,frames,sdpo,seconds,sha256\n')
    print('teacher complete',sha(index))
if __name__=='__main__':
    rows=prepare()
    if sys.argv[1:]!=['--prepare']:main(rows,sys.argv[1:]==['--run'])
