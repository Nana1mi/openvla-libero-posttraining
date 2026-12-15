from pathlib import Path
import csv,statistics
root=Path('outputs/horizon')
def read(name):
    with (root/name).open(encoding='utf8') as f:return list(csv.DictReader(f))
def key(r):return (r['seed'],r['rep'])
routes={key(r):r for r in read('original_teacher/routes.csv')}
rows=read('original_evidence/drift_by_trajectory.csv')
arms=('base','sft','grpo','sdpo','route','srpo')
assert len(rows)==len(set([(key(r),r['arm']) for r in rows]))==192
by={}
for r in rows:
    s=routes[key(r)]
    assert int(r['tokens'])==7*int(s['n']) and r['ok']==s['ok']
    g=('success_' if s['ok']=='1' else 'failure_')+('sibling' if s['available']=='1' else 'alone')
    by.setdefault(g,{}).setdefault(r['arm'],{})[key(r)]=r
out=[]
for g,n in zip(('success_sibling','success_alone','failure_sibling','failure_alone'),(6,1,17,8)):
    m=by[g]
    for arm in arms:
        a=m[arm];assert len(a)==n and a.keys()==m['srpo'].keys()
        tokens=sum(int(x['tokens']) for x in a.values())
        def avg(k):return sum(float(x[k])*int(x['tokens']) for x in a.values())/tokens
        d=[float(a[p]['nll'])-float(m['srpo'][p]['nll']) for p in a]
        out.append(dict(stratum=g,arm=arm,episodes=n,layouts=len(set(k[0] for k in a)),tokens=tokens,kl=avg('kl'),nll=avg('nll'),mean_shift=avg('shift'),episodes_shift_positive=sum(float(x['shift'])>0 for x in a.values()),nll_arm_minus_F_equal_episode=statistics.mean(d),F_lower=sum(v>0 for v in d)))
f=root/'original_evidence/coverage.csv'
with f.open('w',encoding='utf8',newline='') as h:
    writer=csv.DictWriter(h,fieldnames=list(out[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(out)
print(f.read_text(encoding='utf8'))
