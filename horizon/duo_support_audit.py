"""Paired analysis of the two initial training pools. No access to held-out outcomes."""
from collections import Counter
import duo_check as c
import duo_gate

def run():
    duo_gate.main()
    observed=c.one('support')
    if observed['continue_training']!='1':
        raise SystemExit('No online training to audit')
    table=[];counts=[];pairs=[];matrix=[]
    for label,arm in [('A','D'),('B','F')]:
        data=c.episodes('p1'+label,label,1)
        gs,s=c.online(arm,1)
        route=c.rows(arm+'1/routes')
        n=Counter();bits=[]
        for i in range(0,len(data),2):
            g=data[i:i+2];rs=route[i:i+2]
            y=tuple(int(q['ok']) for q in g)
            bits.append(y)
            assert int(gs[i//2]['success'])==sum(y)
            for r,q in zip(g,rs):
                t=int(r['n'])*7
                if sum(y)==0:
                    assert q['fallback']=='1' and float(q['adv'])==0 and not q['teacher']
                    n['zero_tokens']+=t
                elif sum(y)==2:
                    assert q['grpo']=='1' and float(q['adv'])==0 and not q['teacher']
                    n['perfect_tokens']+=t
                elif q['ok']=='1':
                    assert q['grpo']=='1' and float(q['adv'])>0
                    n['reward_tokens']+=t
                else:
                    assert q['sdpo']=='1' and q['teacher']==next(r['sha256'] for r in g if r['ok']=='1')
                    n['distill_tokens']+=t
        assert sum(n.values())==s['tokens']
        assert n['reward_tokens']+n['distill_tokens']==s['active'] and n['distill_tokens']==s['sdpo']
        counts.append(dict(initial=label,arm=arm+'1',first=sum(q[0] for q in bits),second=sum(q[1] for q in bits),
            **{k:s[k] for k in ('wins','all_fail','all_win','mixed','failures','with_peer','no_peer','tokens','active','coverage')},
            **{k:n[k+'_tokens'] for k in ('zero','perfect','reward','distill')}))
        table.append(bits)
    x,y=table
    for p in (0,1):
        pairs.append(c.compare('draw '+str(p+1)+' B-A',[b[p] for b in y],[a[p] for a in x]))
    for src in range(3):
        for dst in range(3):
            matrix.append(dict(base_successes=src,em_successes=dst,
                starts=sum(sum(u)==src and sum(v)==dst for u,v in zip(x,y))))
    assert sum(r['starts'] for r in matrix)==16
    assert matrix[1]['starts']==int(observed['zero_to_mixed'])
    assert matrix[2]['starts']==int(observed['zero_to_perfect'])
    assert matrix[3]['starts']+matrix[6]['starts']==int(observed['new_zeros'])
    c.fixed('support_transitions',matrix)
    c.fixed('support_draws',pairs)
    c.fixed('support_tokens',counts)
    print('Verified 16 paired starts, all A/B routes and token denominators.')
if __name__=='__main__':run()
