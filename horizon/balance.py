"""Compare two data splits, matching pre-goal drift on disjoint historical layouts."""
from pathlib import Path
import sys
import numpy as np
import torch
from verify import read,save,sha
from match_drift import traces

root=Path('horizon/balance')
methods=['sft','teacher','full','shared','balanced','scaled']
arms=['base']+[g+'_'+a for g in ('A','B') for a in methods]
spec=[(k,list(range(99100+100*k,99104+100*k))) for k in range(3)]

def source_heads():
    heads={};meta={}
    for name,checksum,keys in [
        ('complement','113064331cfab9d2d383be7df7dcd25f682510eaae0f8b426d1cf6f14a131f6f',dict(sft4='sft',teacher4='teacher',fwd4='full')),
        ('marginal','898a8e5c94139aaecd841de5e6ce8631133a111e0364a826812fd5fbbac4f358',dict(shared='shared',balanced='balanced'))]:
        folder=Path('horizon')/name;index=folder/'updates.csv';assert sha(index)==checksum
        assert sha(folder/'selection.csv')=='35a4afe3972aace6d0f87e5c1e1b2ca029f197a5f5e76f7fd382925900946759'
        for r in read(index):
            g,mode=r['arm'].split('_');p=Path(r['path'])
            if mode not in keys:continue
            arm=g+'_'+keys[mode];assert arm not in heads and sha(p)==r['sha256']
            assert int(r['updates'])==64 and .00599<float(r['kl'])<=.006001
            heads[arm]=torch.load(p,map_location='cpu',weights_only=True)
            meta[arm]=dict(arm=arm,path=str(p),sha256=r['sha256'],origin=arm,scale=1.)
    assert set(heads)=={a for a in arms[1:] if not a.endswith('_scaled')}
    return heads,meta

@torch.no_grad()
def prepare():
    (root/'ck').mkdir(exist_ok=True,parents=True);heads,meta=source_heads();cache=[];rows=[]
    for s,i,h,z in traces():
        lp=z.log_softmax(-1);dz={a:(h@v.T).double() for a,v in heads.items() if a.endswith(('_full','_balanced'))}
        cache.append((s,lp,lp.exp(),dz))
    def drift(a,split,scale=1.):
        return float(np.mean([float((p*(lp-(lp+scale*d[a]).log_softmax(-1))).sum(-1).mean())
                             for s,lp,p,d in cache if s%2==split]))
    for g in ('A','B'):
        x,y=g+'_full',g+'_balanced';ref,high=sorted((x,y),key=lambda a:drift(a,0));target=drift(ref,0)
        lo,hi=0.,1.
        for _ in range(21):
            m=(lo+hi)/2
            if drift(high,0,m)<=target:lo=m
            else:hi=m
        assert 0<lo<1 and abs(drift(high,0,lo)-target)<1e-8
        arm=g+'_scaled';head=lo*heads[high];p=root/'ck'/f'{arm}.pt'
        if p.exists():torch.testing.assert_close(head,torch.load(p,map_location='cpu',weights_only=True),atol=0,rtol=0)
        else:
            tmp=p.with_suffix('.part');torch.save(head,tmp);tmp.replace(p)
        meta[arm]=dict(arm=arm,path=str(p),sha256=sha(p),origin=high,scale=lo)
        row=dict(split=g,scaled=high,ref=ref,scale=lo,fit_before=drift(high,0),fit_after=drift(high,0,lo),fit_ref=target,
                 check_before=drift(high,1),check_after=drift(high,1,lo),check_ref=drift(ref,1))
        print(row,flush=True);rows.append(row)
    path=root/'weights.csv';records=[meta[a] for a in arms[1:]]
    if path.exists():assert read(path)==[{k:str(v) for k,v in r.items()} for r in records]
    else:assert not (root/'episodes.csv').exists()
    save(path,records);save(root/'matches.csv',rows)

def load():
    assert sha(root/'weights.csv')=='861b436a9a67c7c718ee83f43fbe6e6d7660ff72073d03304f1d2f02b8eb4c67'
    heads,meta=source_heads();rows=read(root/'weights.csv');assert [r['arm'] for r in rows]==arms[1:]
    out=[torch.zeros(256,4096)]
    for row in rows:
        arm=row['arm'];p=Path(row['path']);assert sha(p)==row['sha256']
        ref=row['origin'];scale=float(row['scale']);assert ref[0]==arm[0]
        if arm.endswith('_scaled'):assert ref.endswith(('_full','_balanced')) and 0<scale<1
        else:assert ref==arm and scale==1 and row['sha256']==meta[arm]['sha256']
        w=torch.load(p,map_location='cpu',weights_only=True)
        torch.testing.assert_close(w,scale*heads[ref],atol=0,rtol=0);out.append(w)
    weights=torch.stack(out);assert torch.isfinite(weights).all() and weights.shape==(13,256,4096)
    print('balance heads verified',len(out),sha(root/'weights.csv'),flush=True);return weights

if __name__=='__main__':
    if '--prepare' in sys.argv:prepare();load()
    else:
        from rep import run_panel
        run_panel(root,arms,load().cuda(),spec,2)
