"""Evaluate a frozen prompt-swap panel with paired layout and action noise."""
import sys
from pathlib import Path
import torch
import verify,decode_audit
from verify import read,save,sha
from swap_check import weights as swap_weights
from swap_fit import arms,root as trained
from readout_check import heads as readout_heads
from readout import root as readout,shift,dataset

root=Path('horizon/swap_eval')
names=['base','sft','grpo','dual',*arms,'lora_sft','lora_opsd']
spec=[(k,list(range(108100+100*k,108104+100*k))) for k in range(3)]


def weights(prepare=False):
    assert sha(trained/'weights.csv')=='774fa9acbde79711648553880b2f30dec129572a475535386b9cf397a9c074a5'
    assert sha(trained/'summary.csv')=='77daf0aefce4684e3be1f10d5403424b1345f37e4501bc573d70aaaeea574aeb'
    assert sha(readout/'updates.csv')=='5bd20f7dd731d4b3158d265131a9b259b71a3aedb1734e9fb7ee0b53e5b41ad4'
    assert sha(readout/'summary.csv')=='aad8171b9e16d2d827774a5c3e2adad7820de1e924b95523efbd1a9385682053'
    adapters,_=readout_heads();swapped=swap_weights();heads={'base':torch.zeros(256,4096)};rows=[]
    paths={r['arm']:Path(r['path']) for r in read(trained/'weights.csv')}
    manifest=Path('pcsd/segment/manifest.csv')
    assert sha(manifest)=='3e5ff9737c313faa54e5069a49bb6ca846868d637bd9a01f5e7244abc42d66f8'
    origin={r['file']:r['sha256'] for r in read(manifest)}
    if prepare:
        root.mkdir(exist_ok=True);assert not (root/'episodes.csv').exists()
        b,_=dataset(0)
    for a in names[1:]:
        if a in arms:
            p=paths[a];h=swapped[a].float()
        elif a.startswith('lora_'):
            p=root/(a+'.pt');par=adapters[a];merged=par['b'].double()@par['a'].double();h=merged.float()
            if prepare:
                target=shift(b['h'],'lora',par);actual=b['h']@h.T
                torch.testing.assert_close(actual,target,rtol=.0002,atol=.0002)
                print(a,'merge max',float((actual-target).abs().max()))
            if not p.exists():
                assert prepare
                tmp=p.with_suffix('.part');torch.save(h,tmp);tmp.replace(p)
            saved=torch.load(p,map_location='cpu',weights_only=True)
            torch.testing.assert_close(h,saved,rtol=1e-6,atol=1e-9);h=saved
        else:
            p=Path('pcsd/segment/ck')/(a+'.pt');assert sha(p)==origin[str(p)]
            h=torch.load(p,map_location='cpu',weights_only=True)
        assert h.dtype==torch.float32 and h.shape==(256,4096) and torch.isfinite(h).all()
        heads[a]=h;rows.append(dict(arm=a,path=str(p),sha256=sha(p)))
    assert len({r['sha256'] for r in rows})==9
    index=root/'weights.csv'
    if index.exists():assert read(index)==rows
    else:assert prepare;save(index,rows)
    print('verified swap weights',sha(index));return torch.stack([heads[a] for a in names])


def check_inputs():
    wanted=[s for _,ss in spec for s in ss]
    assert len(set(wanted))==12 and len(names)==10
    for f in root.parent.glob('*/episodes.csv'):
        if f.parent!=root:assert not set(wanted)&{int(r['seed']) for r in read(f) if 'seed' in r}
    table=root/'episodes.csv';rows=read(table) if table.exists() else []
    assert len(rows)%20==0 and len(rows)<=120
    expected=[(s,a) for s in wanted for a in names][:len(rows)]
    assert expected==[(int(r['seed']),r['arm']) for r in rows]
    assert set((root/'test').glob('*.npz'))=={root/'test'/f'{s}_{a}.npz' for s,a in expected}


def audit(partial):
    weights();check_inputs();verify.panels['swap_eval']=(108100,names)
    verify.audit('swap_eval',partial);decode_audit.main('swap_eval')
    rows=read(root/'episodes.csv')
    for f in root.parent.glob('*/episodes.csv'):
        if f.parent==root:continue
        history=read(f)
        for key in ('layout','initial'):
            assert not {r[key] for r in rows}&{r[key] for r in history if key in r}
    if partial:return
    pairs=read(root/'pairs.csv')
    for r in pairs:
        if r['arm']=='positive' and r['reference']=='other':print('primary',r)
    assert len(pairs)==5*10*9


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--prepare']:weights(True);check_inputs()
    elif args==['--check']:weights();check_inputs()
    elif args in (['--audit'],['--audit','--partial']):audit('--partial' in args)
    elif args==['--run']:
        from rep import run_panel
        check_inputs();w=weights().cuda()
        run_panel(root,names,w,[(k,ss[j:j+2]) for k,ss in spec for j in (0,2)],2)
    else:raise ValueError(args)
