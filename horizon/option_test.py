"""Synthetic branch outcomes for checker regression only. No simulator or policy calls."""
import option_check as m
import tempfile,sys
from pathlib import Path
def test():
    prev=m.d
    with tempfile.TemporaryDirectory() as scratch:
        try:
            m.d=Path(scratch)
            for same in (True,False):
                m.d=Path(scratch)/str(same);m.d.mkdir()
                plan=[];rows=[]
                for arm in ['A0','B0','A1','B1','AB','BA']:
                    p='the alphabet soup and the tomato sauce'
                    q='the cream cheese box and the butter'
                    if arm[0]=='B':p,q=q,p
                    text=('put both '+p if arm[1] in '01' else 'put either '+p+' or '+q)+' in the basket'
                    for j in range(24):
                        s=161100+j
                        a=dict(seed=s,arm=arm,text=text,start=str(s),noise=100*s+71+int(arm[1]=='1'),**{'f'+str(z):j for z in range(8)})
                        plan.append(a)
                        ok=int((arm[0]=='A')==((j<12)^(not same and arm[1]=='1')))
                        rows.append(dict(**a,ok=ok,image=str(s),n=520,tokens=3640,gap=0,cmd_error=0,boundary=0,
                                         compliant=ok,count=ok,choice=arm[0] if ok else 'none',end=('1010000' if arm[0]=='A' else '0101000') if ok else '0000000'))
                m.fixed('plan',plan);m.fixed('episodes',rows);m.fixed('checked',rows)
                m.main()
                r,=m.read('summary')
                assert int(r['advance'])==same and float(r['swap'])==24*same and float(r['same'])==24
                assert float(r['ridge'])==(24 if same else 12)
        finally:m.d=prev
    print('verified synthetic repeat and reversal tests')
if __name__=='__main__':test()
