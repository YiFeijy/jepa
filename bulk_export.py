"""Package student-only inference for both expanded refits and replay outer folds."""
from bulk_report import ARMS,OUT,folder,read
from bulk_split import C,ROOT
from kexport import Model
from kverify import replay
from kpredict import inputs,predict,NAMES
from src.kdata import sha256_file
import torch
import numpy as np
import json, tempfile, subprocess, sys, zipfile
from pathlib import Path

DST=ROOT/'models_bulk'
ARMS_NEW=('bulk','pairs','all','joint')

@torch.inference_mode()
def export(arms):
    DST.mkdir(exist_ok=True)
    feat=np.load(C/'features.npz')
    chem=np.load(C/'chem.npy',mmap_mode='r')
    data=np.load(C/'secondary_new_drugs.npz')
    ix=np.linspace(0,len(data['c'])-1,11,dtype=int)
    raw=inputs(feat['cc'][data['c'][ix]],chem[data['d'][ix]],data['dose'][ix])
    (DST/'genes.txt').write_text('\n'.join(feat['genes'])+'\n')
    np.savez(DST/'example.npz',ccle=raw[0].numpy(),chem=raw[1].numpy(),dose_uM=raw[2].numpy())
    info={}
    for a in arms:
        d=folder(a,5)
        net=Model([d],ARMS[a].signature()).eval()
        stats=net.nets[0][1]
        with np.load(C/'corrected.npz') as corr:
            for name in ('mu','sd'):
                np.testing.assert_allclose(getattr(stats,'1_'+name)[0].numpy(),corr[name][0])
        path=DST/f'{a}_pure.ts'
        torch.jit.freeze(torch.jit.trace(net,raw).eval()).save(str(path))
        for n in (1,5,11):
            sample=[x[:n] for x in raw]
            result=predict(*sample,model=path)
            for v,ref in zip(result,net(*sample)):
                np.testing.assert_allclose(v,ref.numpy(),rtol=1e-5,atol=1e-5)
        np.savez(DST/f'{a}_reference.npz',expression24=result[0],function=result[1])
        info[a]=dict(epochs=read(d/'done.json')['epochs'],file=path.name,sha256=sha256_file(path))
    manifest=dict(models=info,seed=42,inputs=['ccle','chem','dose_uM'],function=NAMES,genes_sha256=sha256_file(DST/'genes.txt'))
    (DST/'manifest.json').write_text(json.dumps(manifest,indent=2))
    filename=ROOT/'bulk_inference.zip'
    with zipfile.ZipFile(filename,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('kpredict.py',(ROOT/'kpredict.py').read_text().replace('models_kfunc/k4_pure.ts','models_bulk/joint_pure.ts'))
        files=['example.npz','genes.txt','manifest.json','README.md']
        for a in arms:files.extend([f'{a}_pure.ts',f'{a}_reference.npz'])
        for name in files:z.write(DST/name,'models_bulk/'+name)
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(filename) as z:z.extractall(tmp)
        for a in arms:
            cmd=[sys.executable,'kpredict.py','models_bulk/example.npz','result.npz']
            if a!='joint':cmd+=['--model',f'models_bulk/{a}_pure.ts']
            subprocess.run(cmd,check=True,cwd=tmp)
            with np.load(Path(tmp)/'result.npz') as res,np.load(DST/f'{a}_reference.npz') as ref:
                assert tuple(res['function_names'])==NAMES
                for name in ref.files:np.testing.assert_allclose(res[name],ref[name],atol=1e-5)
    print('archive verified',filename,sha256_file(filename))

if __name__=='__main__':
    replay(ARMS_NEW,OUT,{a:ARMS[a].signature() for a in ARMS_NEW})
    export(ARMS_NEW)
