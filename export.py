"""Build TorchScript modules for final fits. Pure export only contains student computations."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
from fusion import Fusion
from src.config import P_CHEM_RAW,P_DRUG_CAT,SEEDS
from predict import tensors,predict

ROOT=Path(__file__).resolve().parent
DST=ROOT/'models'
CACHE=ROOT/'cache'
DST.mkdir(exist_ok=True)
torch.set_num_threads(2)

class Branch(nn.Module):
    def __init__(self,state,endpoint):
        super().__init__()
        model=Fusion()
        m=model.load_state_dict(state['model'],strict=False)
        assert not m.unexpected_keys and all(k.startswith('teacher.') for k in m.missing_keys)
        self.student=model.student
        self.adapt=model.adapt[endpoint]
        self.j=endpoint
        for name,buf in state['stats'].items():
            self.register_buffer(name,buf)

    def latent(self,ccle,chem,dose):
        c=((ccle-self.cc_mean)/self.cc_sd).clamp(-5,5)
        m=torch.cat([torch.nn.functional.normalize(chem[:,:2048],dim=1),
                     torch.nn.functional.normalize(chem[:,2048:3072],dim=1),
                     ((chem[:,3072:]-self.dense_mean)/self.dense_sd).clamp(-5,5)],1)
        ld=(dose.clamp(1e-6,1.e3).log10()-self.dose_mean)/self.dose_sd
        d=torch.stack([ld,ld.square()],1)
        return self.student.head[self.j](self.student.shared(c,m,d))

    def forward(self,ccle,chem,dose):
        h=self.latent(ccle,chem,dose)
        return self.unscale(self.student.output[self.j](h))

    def unscale(self,out):
        return out*getattr(self,f'{self.j}_sd')+getattr(self,f'{self.j}_mu')

class Model(nn.Module):
    def __init__(self,arm,seeds,fold):
        super().__init__()
        items=[]
        for j in (0,1):
            heads=[]
            for s in seeds:
                path=ROOT/f'out/{arm}_f{fold}_s{s}/best{j}.pt'
                state=torch.load(path,weights_only=True,map_location='cpu')
                assert state['fold']==fold and state['seed']==s
                heads.append(Branch(state,j))
            items.append(nn.ModuleList(heads))
        self.nets=nn.ModuleList(items)

    def forward(self,ccle,chem,dose):
        return tuple(torch.stack([m(ccle,chem,dose) for m in nets]).mean(0) for nets in self.nets)

class WithPrior(nn.Module):
    def __init__(self,ensemble):
        super().__init__()
        self.ensemble=ensemble

    def forward(self,ccle,chem,dose,e_meta,e_priors,v_meta,v_priors):
        outputs=[]
        for nets,meta,prior in zip(self.ensemble.nets,[e_meta,v_meta],[e_priors,v_priors]):
            vals=[]
            for m in nets:
                h=m.latent(ccle,chem,dose)
                p=m.student.output[m.j](h)
                hist,_=m.adapt(h,p,meta,*prior.unbind(1))
                vals.append(m.unscale(hist))
            outputs.append(torch.stack(vals).mean(0))
        return tuple(outputs)

def raw_examples():
    z=np.load(CACHE/'common.npz')
    chem_ids=pd.Index(pd.read_parquet(P_DRUG_CAT,columns=['inchikey']).inchikey).get_indexer(z['drugs'])
    assert chem_ids.min()>=0
    chem=np.load(P_CHEM_RAW,mmap_mode='r')[chem_ids]
    return z['cc'],chem,z

@torch.no_grad()
def export(arm,seeds,fold=5):
    final=fold==5
    stem=('' if arm=='fusion' else arm+'_') if final else 'check_'
    net=Model(arm,seeds,fold).eval()
    hist=WithPrior(net).eval()
    cc,chem,meta=raw_examples()
    np.savetxt(DST/'genes.txt',meta['genes'],fmt='%s')
    r=np.load(CACHE/'rows0.npz')
    sample=np.array([0,1,2])
    c,d=r['cell'][sample],r['drug'][sample]
    x=tensors(cc[c],chem[d],r['dose'][sample])
    np.savez(DST/'example.npz',ccle=cc[c],chem=chem[d],dose_uM=r['dose'][sample],
             model_id=meta['mids'][c],inchikey=meta['drugs'][d])
    for name,model in [('pure',net),('prior',hist)]:
        def extra(n):
            if name=='pure':return ()
            return (torch.zeros(n,12),torch.zeros(n,3,978),torch.zeros(n,12),torch.zeros(n,3,1))
        trace=torch.jit.freeze(torch.jit.trace(model,x+extra(3)).eval())
        path=DST/(stem+name+'.ts')
        trace.save(str(path))
        loaded=torch.jit.load(str(path))
        print(path.name,trace.forward.schema)
        for n in (1,3,19):
            args=tensors(cc[:n],chem[:n],np.geomspace(.01,10,n))
            y=loaded(*args,*extra(n))
            for pred,target in zip(y,net(*args)):
                torch.testing.assert_close(pred,target,atol=2.e-5,rtol=2.e-5)
        if name=='pure':
            a=predict(*x,model=path)
            np.savez(DST/(stem+'example_output.npz'),expression24=a[0],ctrp_pv72=a[1])
        else:
            # Non-empty prior path, read real row-wise prior inputs for each endpoint separately.
            z=np.load(CACHE/f'f{fold}.npz')
            for j in range(2):
                t=np.load(CACHE/f'rows{j}.npz')
                ix=z[f'{j}_train'][:13]
                args=tensors(cc[t['cell'][ix]],chem[t['drug'][ix]],t['dose'][ix])
                ext=list(extra(len(ix)))
                ext[2*j]=torch.from_numpy(z[f'{j}_meta'][ix])
                ext[2*j+1]=torch.from_numpy(np.stack([np.load(CACHE/f'f{fold}_{j}_{k}.npy',mmap_mode='r')[ix] for k in range(3)],1)).float()
                check=loaded(*args,*ext)[j]
                torch.testing.assert_close(check,hist(*args,*ext)[j],atol=2.e-5,rtol=2.e-5)
    print('passed pure equivalence, zero-prior fallback, and non-empty prior checks')

if __name__=='__main__':
    if '--check' in sys.argv:export('fusion',[42],0)
    else:
        export('fusion',SEEDS)
        if (ROOT/'out/masked_f5_s42/done.json').exists():export('masked',SEEDS)
