"""Post-hoc overlap only after the complete Renew terminal checks."""
from renew_check import d,read,fixed
from collections import Counter

def main():
    ep=read('eval/episodes')
    assert len(ep)==len(read('eval/checked_72'))==len(read('eval/progress'))==72
    states={}
    for r,q,t in zip(ep,read('eval/checked_72'),read('eval/progress')):
        assert all(r[k]==q[k] for k in ['seed','arm','sha256'])
        assert all(r[k]==t[k] for k in ['seed','arm','ok'])
        assert int(t['ok'])<=int(t['both_ever'])==int(t['A'])*int(t['B'])
        assert int(t['A'])==int(int(t['tA'])>0) and int(t['B'])==int(int(t['tB'])>0)
        assert int(t['A_only'])+int(t['B_only'])+int(t['both_ever'])+int(t['neither'])==1
        states.setdefault(r['seed'],{})[r['arm']]=r['ok']
    for r in read('eval/progress_summary'):
        g=[x for x in read('eval/progress') if x['arm']==r['arm']]
        assert len(g)==24 and all(int(r[k])==sum(int(x[k]) for x in g) for k in r if k not in ['task','arm'])
    assert len(states)==24
    triples=Counter(''.join(q[a] for a in ('base','old','fresh')) for q in states.values())
    rows=[dict(base=k[0],old=k[1],fresh=k[2],n=triples[k]) for k in (format(i,'03b') for i in range(8))]
    fixed('eval/overlap',rows)
    print(triples)

if __name__=='__main__':main()
