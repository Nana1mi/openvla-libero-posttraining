"""Secondary paired path audit. Run on Research host only after the entire binding endpoint passes."""
from binding_common import *
import itertools
def addr(r):
    return root/'raw'/('_'.join(r[k] for k in ('seed','mode','x'))+'.npz')
def compare(r,t):
    assert r['start']==t['start'] and r['image']==t['image'] and r['noise']==t['noise']
    for e in (r,t):assert sha(addr(e))==e['sha256']
    with np.load(addr(r),allow_pickle=False) as x,np.load(addr(t),allow_pickle=False) as y:
        u=x['actions'];v=y['actions'];n=min(len(u),len(v))
        assert np.array_equal(x['u'][:n],y['u'][:n])
        ix=np.flatnonzero((u[:n]!=v[:n]).any(1))
        first=int(ix[0]) if len(ix) else -1
        m=first+1 if first>=0 else n
        for k in ['states','imagesha','grip']:assert np.array_equal(x[k][:m],y[k][:m]),(k,r['seed'],r['mode'])
        assert np.array_equal(x['post'][:m-1],y['post'][:m-1])
        if first<0:assert len(u)==len(v) and r['end']==t['end']
        def touch(z):
            b=z['hits'][:,2:4]
            ii=np.flatnonzero(b.any(1))
            return int(ii[0]) if len(ii) else -1
        nt=touch(x);xt=touch(y)
        return dict(seed=r['seed'],a=r['a'],mode=r['mode'],first_control=first,verified_states=m,
                    first_contact_N=nt,first_contact_X=xt,same_terminal=int(r['end']==t['end']),
                    joint=int(r['ok']==t['ok']=='1'),fixed_N=int(r['count']==t['count']=='1' and r['end']==t['end'] and r['ok']=='1'),
                    fixed_X=int(r['count']==t['count']=='1' and r['end']==t['end'] and t['ok']=='1'))
def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    assert (root/'summary.csv').is_file()
    ep=read(root/'checked.csv');assert len(ep)==96 and ep==read(root/'episodes.csv')
    ix={(e['seed'],e['mode'],e['x']):e for e in ep}
    v=[compare(ix[s,m,'0'],ix[s,m,'1']) for s in sorted({r['seed'] for r in ep}) for m in modes]
    assert len(v)==48
    for e in read(root/'joint.csv'):
        for r in v:
            if e['seed']==r['seed']:assert r['joint']==int(e[r['mode']])
    fixed(root/'paths.csv',v)
    print('verified 48 paired prefixes',sum(r['verified_states'] for r in v))
if __name__=='__main__':main()
