import h5py, numpy as np, io, subprocess, hashlib
from pathlib import Path
url='https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/resolve/main/libero_10/LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket_demo.hdf5'
class Ranges(io.RawIOBase):
    size=1467540242
    def __init__(self):
        self.pos=0
        self.cache={}
    def seek(self,p,w=0):
        self.pos=[0,self.pos,self.size][w]+p
        return self.pos
    def tell(self):return self.pos
    def readinto(self,buf):
        start=self.pos
        while self.pos<min(self.size,start+len(buf)):
            page=2**26 if self.pos<2**26 else 2**20
            off=self.pos//page*page
            if off not in self.cache:
                p=Path('work')/('first.bin' if not off else f'page_{off}.bin')
                end=min(off+page,self.size)-1
                if not p.exists():
                    subprocess.run(['curl.exe','-fsSL','--retry','2','--max-time','120','-r',f'{off}-{end}',url+f'?range={off}','-o',str(p)],check=True)
                block=p.read_bytes()
                print(off,len(block),hashlib.sha256(block).hexdigest(),flush=True)
                assert len(block)==end-off+1
                self.cache[off]=block
            block=self.cache[off]
            n=min(len(block)-(self.pos-off),len(buf)-(self.pos-start))
            buf[self.pos-start:self.pos-start+n]=block[self.pos-off:self.pos-off+n]
            self.pos+=n
        return self.pos-start
with h5py.File(Ranges(),'r') as f:
    d=f['data/demo_0']
    print(list(d),list(d['obs']),d['actions'].shape,d['rewards'][-1],d['actions'][:2])
    assert d['rewards'][-1]>0
    data={k:d[k][:] for k in ('actions','rewards','states')}
    data.update({k:v[:] for k,v in d['obs'].items()})
    print({k:v.shape for k,v in data.items()})
    np.savez_compressed('outputs/demo0.npz',**data)
