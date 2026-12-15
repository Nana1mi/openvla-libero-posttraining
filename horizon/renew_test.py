"""CPU-only regression of the dataset logic on archived training rows, not a new experiment."""
from pathlib import Path
import tempfile,os
import renew_data as rd
from verify import read
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
def main():
    root=rd.root;source=rd.source
    old=read(root.parent/'retry/selection.csv')
    expected=[e for e in old if e['side'] in ['cal','fresh']]
    inputs=[{k:v for k,v in r.items() if k not in ('arm','index')} for r in read(root.parent/'retry/allocation.csv') if r['arm']=='fresh']
    assert len(inputs)==64
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        try:
            rd.root=Path(tmp)
            rd.source=lambda:inputs
            d=rd.selected()
            assert [{k:str(v) for k,v in q.items()} for q in d]==expected
            for q in d:rd.samples(q)
            assert rd.selected()==d
            print('verified archived reconstruction',len(d))
        finally:
            rd.root=root;rd.source=source
if __name__=='__main__':main()
