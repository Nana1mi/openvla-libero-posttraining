"""Paired online cold-start probe. Never use any held-out score as an input."""
import duo_check as c
def main():
    c.plan();c.init()
    x,y=[c.episodes('p1'+a,a,1) for a in 'AB']
    assert all(all(u[k]==v[k] for k in ['seed','rep','noise','start','image']) for u,v in zip(x,y))
    counts=lambda g:[sum(int(q['ok']) for q in g[i:i+2]) for i in range(0,32,2)]
    a,b=counts(x),counts(y)
    test=c.compare('B-A at least one success',[int(t>0) for t in b],[int(t>0) for t in a])
    mixed=c.compare('B-A mixed groups',[int(t==1) for t in b],[int(t==1) for t in a])
    c.fixed('support_pairs',[test,mixed])
    c.fixed('support_layouts',[dict(seed=x[i*2]['seed'],base=u,em=v) for i,(u,v) in enumerate(zip(a,b))])
    c.fixed('support',[dict(continue_training=int(0 in a or 0 in b),base_zero=a.count(0),em_zero=b.count(0),
      base_success=sum(a),em_success=sum(b),base_mixed=a.count(1),em_mixed=b.count(1),
      zero_to_mixed=sum(i==0 and j==1 for i,j in zip(a,b)),zero_to_perfect=sum(i==0 and j==2 for i,j in zip(a,b)),
      new_zeros=test['losses'],net=test['net'],p=test['p'])])
    print('verified online support for 16 paired starts')
if __name__=='__main__':main()
