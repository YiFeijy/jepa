"""Export pure inference only. Compare against GPU test predictions and run zip in a fresh process."""
from pathlib import Path
import json,tempfile,sys,subprocess,zipfile
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from query_train import ROOT,OUT,run_dir,signature,folder,read
from query_bank import K,C,parent_signature
from query_warm import version
from query_sweep import fingerprint
from query_model import QueryModel
from kexport import Model,tables
from kpredict import inputs,predict,NAMES
from src.kdata import sha256_file

DST=ROOT/'models_query'
torch.set_num_threads(2)

class Deploy(nn.Module):
    def __init__(self,f,arm):
        super().__init__()
        self.base=Model([folder('joint',f)],parent_signature())
        self.arm=arm
        if arm=='joint':return
        path=run_dir(f,arm)
        saved=torch.load(path/'model.pt',map_location='cpu',weights_only=True)
        assert saved['signature']==(signature() if arm=='soft' else version())
        assert saved['epoch']==read(path/'done.json')['epoch']
        if arm=='sweep':assert read(path/'sweep.json')['fingerprint']==fingerprint()
        q=QueryModel()
        q.load_state_dict(saved['state'])
        self.student=q.student

    def forward(self,c,m,x):
        e,v=self.base(c,m,x)
        if self.arm=='joint':return e,v
        b=self.base.nets[0][0]
        cell=((c-b.cc_mean)/b.cc_sd).clamp(-5,5)
        chem=torch.cat([F.normalize(m[:,:2048],dim=1),F.normalize(m[:,2048:3072],dim=1),
                        ((m[:,3072:]-b.dense_mean)/b.dense_sd).clamp(-5,5)],1)
        u=(x.clamp(1e-6,1e3).log10()-b.dose_mean)/b.dose_sd
        h=b.student.shared(cell,chem,torch.stack([u,u.square()],1))
        out=[]
        for j,p in enumerate((e,v)):
            correction=self.student(j,h,torch.zeros_like(p))[0]
            out.append(p+correction*getattr(b,f'{j}_sd'))
        return out[0],out[1]

@torch.no_grad()
def replay():
    cc,m,_=tables()
    rows=[dict(np.load(K/f'rows{j}.npz')) for j in (0,1)]
    y=np.load(K/'y0.npy',mmap_mode='r')
    records=[]
    for f in range(5):
        for arm in ('soft','warm','sweep'):
            net=Deploy(f,arm).eval()
            for j,r in enumerate(rows):
                a=dict(np.load(run_dir(f,arm)/f'test{j}.npz'))
                for dim in (range(4) if j else [-1]):
                    valid=np.flatnonzero(a['mask'][:,dim]) if j else np.arange(len(a['index']))
                    take=valid[np.linspace(0,len(valid)-1,min(len(valid),256),dtype=int)]
                    i=a['index'][take]
                    args=inputs(cc[r['cell'][i]],m[r['drug'][i]],r['dose'][i])
                    p=net(*args)[j]
                    if j:
                        value=p[:,dim].numpy()
                        ref=a['pure'][take,dim]
                    else:
                        truth=torch.tensor(y[i])
                        value=F.cosine_similarity(truth-truth.mean(1,True),p-p.mean(1,True)).numpy()
                        ref=a['pure'][take]
                    delta=np.abs(value-ref)
                    assert np.isfinite(delta).all() and delta.mean()<.004
                    records.append([arm,f,dim,len(i),delta.mean(),delta.max()])
    df=pd.DataFrame(records,columns=['arm','fold','dimension','n','mae','max'])
    print(df[['mae','max']].max(),flush=True)
    df.to_csv(OUT/'replay.csv',index=False)

@torch.no_grad()
def export():
    DST.mkdir(exist_ok=True)
    x=np.load(C/'features.npz')
    a=np.load(C/'secondary_new_drugs.npz')
    i=np.linspace(0,len(a['c'])-1,11,dtype=int)
    raw=inputs(x['cc'][a['c'][i]],np.load(C/'chem.npy',mmap_mode='r')[a['d'][i]],a['dose'][i])
    np.savez(DST/'example.npz',ccle=raw[0],chem=raw[1],dose_uM=raw[2])
    (DST/'genes.txt').write_text('\n'.join(x['genes'])+'\n')
    info={}
    for arm in ['soft','warm','sweep','joint']:
        net=Deploy(5,arm).eval()
        path=DST/f'{arm}.ts'
        ts=torch.jit.freeze(torch.jit.trace(net,raw).eval())
        assert 'teacher' not in str(ts.inlined_graph)
        ts.save(str(path))
        for n in (1,4,11):
            sub=[v[:n] for v in raw]
            actual=predict(*sub,model=path)
            for pred,expect in zip(actual,net(*sub)):
                np.testing.assert_allclose(pred,expect.numpy(),rtol=1e-5,atol=1e-5)
        np.savez(DST/f'{arm}_reference.npz',expression24=actual[0],function=actual[1])
        info[arm]=sha256_file(path)
    (DST/'manifest.json').write_text(json.dumps(dict(models=info,columns=NAMES,genes=sha256_file(DST/'genes.txt')),indent=2))
    archive=ROOT/'query_inference.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('kpredict.py',(ROOT/'kpredict.py').read_text().replace('models_kfunc/k4_pure.ts','models_query/soft.ts'))
        for name in ('README.md','manifest.json','example.npz','genes.txt',*[a+'.ts' for a in info],*[a+'_reference.npz' for a in info]):
            z.write(DST/name,'models_query/'+name)
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(archive) as z:z.extractall(tmp)
        for arm in info:
            subprocess.run([sys.executable,'kpredict.py','models_query/example.npz','result.npz','--model',f'models_query/{arm}.ts'],cwd=tmp,check=True)
            with np.load(Path(tmp)/'result.npz') as actual,np.load(DST/f'{arm}_reference.npz') as ref:
                for k in ref.files:np.testing.assert_allclose(actual[k],ref[k],atol=1e-5)
    print('verified',sha256_file(archive))

if __name__=='__main__':
    replay()
    export()
