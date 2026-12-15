"""Does the descriptive difference in retention reproduce? No model selection by strata."""
from online2_panel import read,save,home,names,math
import sys
def assess(folder):
    ep=read(folder/'episodes.csv');ck=read(folder/'checked_192.csv')
    assert len(ep)==len(ck)==192
    assert all(r['sha256']==s['sha256'] for r,s in zip(ep,ck))
    values={(r['seed'],r['arm']):int(r['ok']) for r in ep}
    assert len(values)==192
    pairs=read(folder/'pairs.csv');out=[]
    for arm in names[1:-1]:
        net=0
        for label in (1,0):
            seeds=sorted(s for (s,a),v in values.items() if a=='base' and v==label)
            z=[values[s,'srpo']-values[s,arm] for s in seeds]
            wins=z.count(1);losses=z.count(-1);m=wins+losses
            net+=sum(z)
            out.append(dict(contrast='srpo-'+arm,base_success=label,n=len(seeds),wins=wins,losses=losses,ties=z.count(0),
                net=sum(z),delta=sum(z)/len(z) if z else 'NA',
                descriptive_p=min(1,2*sum(math.comb(m,i) for i in range(min(wins,losses)+1))/2**m) if z else 'NA'))
        row,=[r for r in pairs if r['group']=='all' and r['contrast']=='srpo-'+arm]
        assert net==int(row['wins'])-int(row['losses'])
    save(folder/'strata_pairs.csv',out)
    print(folder.name,'verified strata',len(out))
if __name__=='__main__':
    assess(home/'original_eval')
    if sys.argv[1:]==['--second']:assess(home/'online2'/'eval')
