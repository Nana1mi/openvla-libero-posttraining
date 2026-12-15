"""Post-hoc four-frame control. The nearest rule uses only wrist positions and the initial object location."""
from bystander import *
from math import comb
def main():
    plan=read(root/'plan.csv');ep=read(root/'episodes.csv');v=read(root/'events.csv')
    out=[]
    for r,a in zip(plan,ep):
        q=root/'raw'/(r['seed']+'.npz');assert sha(q)==a['sha256'] and sha(Path(r['path']))==r['raw']
        with np.load(q,allow_pickle=False) as x,np.load(r['path'],allow_pickle=False) as z:
            p=z['post'][:,:3];s=x['start'];y=x['xyz'];h=x['hits'];names=x['names'];n=len(p)
            assert n==int(a['n']) and h.shape==(n,len(names))
            for j,name in enumerate(names):
                t,=[e for e in v if e['seed']==r['seed'] and e['item']==str(name)]
                dist=np.linalg.norm(p-s[j],axis=1);ix=np.argsort(dist,kind='stable')[:4]
                for m,b in [('contact',h[:,j]),('motion',np.linalg.norm(y[:,j]-s[j],axis=1)*1000>5)]:
                    assert int(b.any())==int(t[m])
                    c=int(b.sum());expected=1-comb(n-c,4)/comb(n,4)
                    out.append(dict(seed=r['seed'],task=r['task'],ok=a['ok'],item=str(name),event=m,n=n,steps=c,
                        midpoint=t[m[0]+'4'],nearest=int(b[ix].any()),first=int(b.argmax())+1 if c else -1,expected=expected))
    assert len(out)==288
    fixed(root/'sparse.csv',out)
    for m in ['contact','motion']:
        w=[t for t in out if t['ok']=='1' and t['event']==m and t['steps']]
        print(m,len(w),'steps',[t['steps'] for t in w],'mid',sum(int(t['midpoint']) for t in w),'near',sum(t['nearest'] for t in w),'uniform expected',sum(t['expected'] for t in w))
if __name__=='__main__':main()
