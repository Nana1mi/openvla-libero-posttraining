from pathlib import Path
import hashlib,subprocess,time,os,concurrent.futures as cf
os.umask(0o077)
root=Path('native/model');root.mkdir(parents=True,exist_ok=True)
repo='https://huggingface.co/openvla/openvla-7b-finetuned-libero-10/resolve/80970322773f81baa2e22fe495d0487b93a05cfa/'
parts=[(4925122448,'72f7196d8768c104073d7e9104ad8023cb27727191de1a490612886428b18c51'),(4947392496,'92a60a88c7dad2ba1fccc4acbebef98fc7a894891bc49f2e21cfbf1600daf413'),(4947417456,'12b45ae85535565148907e379d6f35bcba83b9497006ff3b66658fa412ffac85'),(262668432,'d3b8e759db56b86709c56f8d156952415dd64e101feccfd01e701487041dd8c1')]
start=time.monotonic(); block=64*1024**2
def get(arg):
    name,lo,hi=arg
    dst=root/(name+('.%010d'%lo if hi else ''))
    if dst.exists() and (not hi or dst.stat().st_size==hi-lo):return
    tmp=dst.with_suffix(dst.suffix+'.partial')
    for attempt in range(5):
        cmd=['curl','-fsSL','--connect-timeout','15','-m','180','-o',str(tmp)]
        if hi:cmd+=['-r',f'{lo}-{hi-1}','--max-filesize',str(hi-lo)]
        if subprocess.call(cmd+[repo+name])==0 and (not hi or tmp.stat().st_size==hi-lo):
            tmp.replace(dst);return
        time.sleep(2**attempt)
    raise RuntimeError(arg)
jobs=[(n,0,0) for n in 'config.json tokenizer.json tokenizer_config.json special_tokens_map.json preprocessor_config.json generation_config.json added_tokens.json model.safetensors.index.json'.split()]
for i,(size,h) in enumerate(parts,1):
    name=f'model-{i:05}-of-00004.safetensors'
    if not (root/name).exists():jobs.extend((name,j,min(size,j+block)) for j in range(0,size,block))
with cf.ThreadPoolExecutor(8) as pool:
    done=0
    for i,f in enumerate(cf.as_completed([pool.submit(get,j) for j in jobs]),1):
        f.result();done+=1
        if done%5==0:print(done,len(jobs),round(time.monotonic()-start,1),flush=True)
for i,(size,h) in enumerate(parts,1):
    name=f'model-{i:05}-of-00004.safetensors';dst=root/name;tmp=root/(name+'.merge')
    if dst.exists():
        with dst.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h
        continue
    digest=hashlib.sha256()
    with tmp.open('wb') as f:
        for j in range(0,size,block):
            b=(root/(name+'.%010d'%j)).read_bytes();digest.update(b);f.write(b)
    assert digest.hexdigest()==h,(name,digest.hexdigest());tmp.replace(dst)
    for j in range(0,size,block):(root/(name+'.%010d'%j)).unlink()
    print(name,h,flush=True)
print('verified',time.monotonic()-start)
