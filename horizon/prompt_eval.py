"""Frozen prompt polarity on segment and single-step histories. No test-time teachers."""
from pathlib import Path
import sys,os
import torch
import prompt_verify as verify
import decode_audit
from draw_check import audit as check_draws
from verify import sha,read,save,compare
from rep import run_panel

root=Path('horizon/prompt_eval')
names=['base']+[p+'_'+a for p in ('single','segment') for a in ('positive','other','common','sft','grpo','road')]
first=111100
spec=[(k,[first+100*k+i]) for k in range(3) for i in range(8)]
seeds=[ss[0] for k,ss in spec]

def inputs(prepare=False):
    assert sha(root.parent/'verify.py')=='04a9675667a6b48bc9f2dae28314e7ef4ff77ba7fa55b085d73b792a45e1bf3a'
    assert (root.parent/'prompt_verify.py').read_text()==(root.parent/'verify.py').read_text().replace("count=6 if job=='transfer' else 4","assert job=='prompt_eval';count=8")
    sources=[Path(__file__),Path('pcsd/evaluate.py'),Path('native/launch.sh')]+[root.parent/f for f in ('prompt_verify.py','rep.py','draw_check.py','decode_audit.py','start_prompt.sh','after_block.sh','prompt_protocol.md','prompt_repeat/source.csv')]
    for r in read(root.parent/'prompt_repeat/source.csv'):assert sha(Path(r['path']))==r['sha256']
    link=[dict(path=str(p),sha256=sha(p)) for p in sources]
    refs={};info=[]
    for code,d,check,manifest,sig in [
        ('single',Path('pcsd'),'0088c56d9466a04781bed96198a993a13fe3076d5ca49a029cbcebf2f3c5626e',root.parent/'prompt_repeat/triplet.csv','6b199d4804a68dde994ac5d1b0d8d452c4565936ff7ae531ccf6603f62b9bc46'),
        ('segment',Path('pcsd/segment'),'3e5ff9737c313faa54e5069a49bb6ca846868d637bd9a01f5e7244abc42d66f8',root.parent/'swap/weights.csv','774fa9acbde79711648553880b2f30dec129572a475535386b9cf397a9c074a5')]:
        assert sha(d/'manifest.csv')==check and sha(manifest)==sig
        trip={r['arm']:r for r in read(manifest)}
        orig={r['file']:r['sha256'] for r in read(d/'manifest.csv')}
        for a in ('positive','other','common','sft','grpo','road'):
            if a in trip:
                r=trip[a];path=Path(r['path']);digest=r['sha256']
                assert sha(path.parent/(a+'_train.csv'))==r['trace'] and sha(path.parent/(a+'_update.csv'))==r['metrics']
            else:
                path=d/'ck'/(a+'.pt');digest=orig[str(path)]
            assert sha(path)==digest
            w=torch.load(path,map_location='cpu',weights_only=True)
            assert w.shape==(256,4096) and w.dtype==torch.float32 and torch.isfinite(w).all() and not w.requires_grad
            name=code+'_'+a;refs[name]=w;info.append(dict(arm=name,path=str(path),sha256=digest))
    assert list(refs)==names[1:] and len({r['sha256'] for r in info})==12
    if prepare:root.mkdir(exist_ok=True)
    for path,table in [(root/'weights.csv',info),(root/'source.csv',link)]:
        if path.exists():assert read(path)==table
        else:assert prepare and not (root/'episodes.csv').exists();save(path,table)
    print('verified prompt weights',sha(root/'weights.csv'),sha(root/'source.csv'))
    return torch.stack([torch.zeros(256,4096)]+list(refs.values()))

def validate(rows,strict):
    plan=[(s,a) for s in seeds for a in names]
    assert len(plan)==312 and len(rows)%13==0 and [(int(r['seed']),r['arm']) for r in rows]==plan[:len(rows)]
    if strict:assert set((root/'test').glob('*.npz'))=={root/'test'/f'{s}_{a}.npz' for s,a in plan[:len(rows)]}
    for f in root.parent.glob('*/episodes.csv'):
        if f.parent==root:continue
        prior=read(f);assert not set(map(str,seeds)).intersection(r['seed'] for r in prior if 'seed' in r)
        for key in ('initial','layout'):
            assert {r[key] for r in rows}.isdisjoint(r[key] for r in prior if key in r)
    if rows:assert len({r['initial'] for r in rows})*13==len(rows)

def main():
    args=sys.argv[1:];w=inputs(args==['--prepare'])
    path=root/'episodes.csv';rows=read(path) if path.exists() else []
    validate(rows,'--partial' not in args)
    if args in (['--check'],['--prepare']):
        assert compare([[1]*8]*3)['p_exact']==2**-23 and compare([[0]*8]*3)['ties']==24
        try:validate([dict(seed=1,arm='wrong')]*13,False)
        except AssertionError:pass
        else:raise AssertionError('failed to reject wrong panel')
        print('passed schedule and negative control');return
    if args==['--run']:
        assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-REPLACE-WITH-YOUR-UUID'
        run_panel(root,names,w.cuda(),spec,1);return
    assert args in (['--audit'],['--audit','--partial']) and rows
    stamp=sha(path);verify.panels[root.name]=(first,names);decode_audit.panels[root.name]=(first,names)
    verify.audit(root.name,'--partial' in args);decode_audit.main(root.name)
    assert sha(path)==stamp
    if '--partial' in args:return
    check_draws(root.name);assert sha(path)==stamp
    pairs=read(root/'pairs.csv');assert len(pairs)==5*13*12
    for r in pairs:
        if r['arm']=='single_positive' and r['reference']=='single_other':print('primary',r)
    print('verified complete panel',len(rows),stamp)

if __name__=='__main__':main()
