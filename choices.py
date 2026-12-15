from stats import load,write
from collections import defaultdict
import numpy as np
episodes=load('eval_episodes.csv');chunks=load('eval_chunks.csv')
arms=defaultdict(dict);steps=defaultdict(list)
for r in episodes:arms[r['arm']][r['seed']]=r
for c in chunks:steps[c['name']].append(c)
out=[]
for a,b in [('E2','Fonly'),('E2','Sonly'),('Sonly','Teacher'),('E2','E1'),('E6','EM2'),('E6','E1'),('E2','E0'),('E1','E0'),('EM2','E0'),('E2_32','E2'),('E1_32','E1'),('E6_32','E6')]:
    seeds=sorted(set(arms[a])&set(arms[b]));diff=[];wins=losses=0;common=changed=0
    for s in seeds:
        x,y=arms[a][s],arms[b][s];wins+=int(x['ok']>y['ok']);losses+=int(x['ok']<y['ok'])
        for p,q in zip(steps[x['name']],steps[y['name']]):
            assert p['proposal_sha']==q['proposal_sha']
            common+=1
            if p['chosen']!=q['chosen']:
                diff.append(int(p['j']));changed+=1;break
        else:assert x['ok']==y['ok'] and x['steps']==y['steps']
    out.append(dict(arm=a,ref=b,n=len(seeds),diff_episodes=changed,unchanged=len(seeds)-changed,wins=wins,losses=losses,common_queries=common,first_different_chunk_0based=' '.join(map(str,diff))))
write('choices.csv',out)
