"""Verify completed batches without reporting success until all task blocks pass."""
from retry_eval import inspect,root,plan,read,fixed,names
import sys,os,hashlib
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='-1'
def main():
    ep=read(root/'episodes.csv');n=len(ep);todo=plan()
    assert 0<n<=240 and n%12==0
    prefix=[];seen={}
    for row,r in zip(ep,todo):
        v,c=inspect(r,True)
        assert row=={k:str(value) for k,value in v.items()}
        assert seen.setdefault(r['seed'],(row['initial'],row['image']))==(row['initial'],row['image'])
        prefix.append(c)
    assert len(set(seen.values()))==len(seen)
    for f in root.glob('blind_*.csv'):
        prev=read(f)
        assert len(prev)==int(f.stem.split('_')[1])<=n
        assert prev==[{k:str(v) for k,v in r.items()} for r in prefix[:len(prev)]]
    fixed(root/f'blind_{n}.csv',prefix)
    print('checked',n,'boundaries',sum(int(r['boundary']) for r in prefix))
    if n<240 or '--final' not in sys.argv:return
    assert read(root/'checked_240.csv')==read(root/'blind_240.csv')
    assert len(read(root/'summary.csv'))==25
    rows=[]
    for g in ['all','0','1','2','3']:
        sub=[r for r in ep if g in ('all',r['task'])]
        ix={(r['arm'],r['seed']):int(r['ok']) for r in sub}
        ss={s for _,s in ix}
        for a in names:
            count=lambda u,v:sum(ix['base',s]==u and ix[a,s]==v for s in ss)
            rows.append(dict(group=g,arm=a,retained=count(1,1),lost=count(1,0),gained=count(0,1),missed=count(0,0)))
    fixed(root/'retention.csv',rows)
    compare=lambda g,a,b:sum((2*int(r['ok'])-1)*(int(r['arm']==a)-int(r['arm']==b)) for r in ep if g in ('all',r['task']))//2
    margins=[compare('all','retry',a) for a in ('shuffle','fresh','repeat','base')]
    tasks=[compare(g,'retry','shuffle') for g in '0123']
    screen=read(root.parent/'screen.csv')
    gains=[sum(int(r[k])*((r['arm']=='retry')-(r['arm']=='shuffle')) for r in screen) for k in ('rescued','covered')]
    passed=min(gains)>0 and min(margins[:2])>=5 and min(margins[2:])>0 and sum(x>0 for x in tasks)>=3
    print('retry vs shuffle/fresh/repeat/base',margins,'vs shuffle by task',tasks,'acquisition',gains,'screen passed',passed)
if __name__=='__main__':main()
