"""Export selected student snapshots. Score only validation-selected outer-fold models."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import pandas as pd
import torch
from torch import nn
from kfusion import KFusion
from ktrain import C,ROOT,OUT,signature
from src.kconfig import P_DRUG_CAT,P_CHEM_RAW,GRID_TO_FUNC_DIMS,FUNC_DIM_TO_ASSAY,KFUNC_NAMES
from kpredict import inputs,predict,NAMES
from export import Branch as Base

DST=ROOT/'models_kfunc'
torch.set_num_threads(2)

class Branch(Base):
    def __init__(self,state,d):
        nn.Module.__init__(self)
        net=KFusion()
        missing=net.load_state_dict(state['model'],strict=False)
        assert not missing.unexpected_keys and all(k.startswith('teacher.') for k in missing.missing_keys)
        self.j=int(d>0)
        self.d=d-1
        self.student=net.student
        self.adapt=net.adapt[self.j]
        for name,value in state['stats'].items():self.register_buffer(name,value)
        if self.j:
            mask=torch.zeros(4)
            mask[list(GRID_TO_FUNC_DIMS[FUNC_DIM_TO_ASSAY[self.d]])]=1
            self.register_buffer('observed',mask)

    def forward(self,ccle,chem,dose,meta=None,bank=None):
        h=self.latent(ccle,chem,dose)
        v=self.student.output[self.j](h)
        if meta is not None:
            if self.j:
                mask=self.observed.expand_as(v)
                v=self.adapt(h,v,mask,meta[:,FUNC_DIM_TO_ASSAY[self.d]],*bank.unbind(1))[0]
            else:v=self.adapt(h,v,meta,*bank.unbind(1))[0]
        native=self.unscale(v)
        return native[:,self.d:self.d+1] if self.j else native

class Model(nn.Module):
    def __init__(self,locations,expected_signature=None):
        super().__init__()
        self.nets=nn.ModuleList()
        for directory in locations:
            done=json.loads((directory/'done.json').read_text())
            assert done['signature']==(expected_signature or signature())
            heads=nn.ModuleList()
            for d in range(5):
                state=torch.load(directory/f'best{d}.pt',weights_only=True,map_location='cpu')
                assert state['epoch']==done['epochs'][d] and state['fold']==done['fold']
                heads.append(Branch(state,d))
            self.nets.append(heads)

    def forward(self,ccle,chem,dose,em=None,eb=None,fm=None,fb=None):
        outputs=[]
        for heads in self.nets:
            e=heads[0](ccle,chem,dose,em,eb)
            f=torch.cat([heads[d](ccle,chem,dose,fm,fb) for d in range(1,5)],1)
            outputs.append((e,f))
        return tuple(torch.stack(values).mean(0) for values in zip(*outputs))

class History(nn.Module):
    def __init__(self,model):
        super().__init__()
        self.model=model
    def forward(self,ccle,chem,dose,em,eb,fm,fb):
        return self.model(ccle,chem,dose,em,eb,fm,fb)

def tables():
    with np.load(C/'common.npz') as z:
        lookup=pd.Index(pd.read_parquet(P_DRUG_CAT,columns=['inchikey']).inchikey).get_indexer(z['drugs'])
        assert (lookup>=0).all()
        return z['cc'],np.load(P_CHEM_RAW,mmap_mode='r')[lookup],z['genes']

def from_rows(fold,j,ix,cc,chem):
    with np.load(C/f'rows{j}.npz') as r:
        raw=inputs(cc[r['cell'][ix]],chem[r['drug'][ix]],r['dose'][ix])
        assay=r['assay'][ix]
    with np.load(C/f'f{fold}.npz') as z:
        meta=torch.from_numpy(z[f'{j}_meta'][ix])
    bank=torch.from_numpy(np.stack([np.load(C/f'f{fold}_{j}_{i}.npy',mmap_mode='r')[ix] for i in range(3)],1)).float()
    n=len(ix)
    hist=[torch.zeros(n,12),torch.zeros(n,3,978),torch.zeros(n,3,12),torch.zeros(n,3,4)]
    if j:
        hist[2][torch.arange(n),torch.as_tensor(assay,dtype=torch.long)]=meta
        hist[3]=bank
    else:hist[:2]=meta,bank
    return raw,hist

@torch.inference_mode()
def export(seeds,smoke):
    assert NAMES==KFUNC_NAMES
    dst=OUT/'smoke' if smoke else DST
    dst.mkdir(exist_ok=True)
    locations=[dst] if smoke else [OUT/f'k4_f5_s{s}' for s in seeds]
    model=Model(locations).eval()
    cc,chem,genes=tables()
    np.savetxt(dst/'genes.txt',genes,fmt='%s')
    f=0 if smoke else 5
    ix=np.array([0,1,464256,464257,804326])
    x,h=from_rows(f,1,ix,cc,chem)
    np.savez(dst/'example.npz',ccle=x[0].numpy(),chem=x[1].numpy(),dose_uM=x[2].numpy())
    for name,net,extra in [('pure',model,()),('prior',History(model).eval(),tuple(h))]:
        mod=torch.jit.freeze(torch.jit.trace(net,x+extra).eval())
        mod.save(str(dst/f'k4_{name}.ts'))
    pure=torch.jit.load(str(dst/'k4_pure.ts'))
    prior=torch.jit.load(str(dst/'k4_prior.ts'))
    for j,ii in [(1,ix),(0,np.arange(11)),(1,ix[-1:])]:
        xx,hh=from_rows(f,j,ii,cc,chem)
        torch.testing.assert_close(pure(*xx),model(*xx))
        torch.testing.assert_close(prior(*xx,*hh),model(*xx,*hh))
        torch.testing.assert_close(prior(*xx,*[torch.zeros_like(v) for v in hh]),pure(*xx))
    e,v=predict(*x,model=dst/'k4_pure.ts')
    np.savez(dst/'reference.npz',expression24=e,function=v,function_names=np.asarray(NAMES))
    print('Passed four native readouts, expression, TorchScript equivalence and missing-history fallback',e.shape,v.shape)
    if not smoke:
        info=dict(seeds=seeds,training_signature=signature(),columns=NAMES,sha256={})
        for file in ['k4_prior.ts','k4_pure.ts','genes.txt','example.npz','reference.npz']:
            info['sha256'][file]=hashlib.sha256((dst/file).read_bytes()).hexdigest()
        (dst/'manifest.json').write_text(json.dumps(info,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',nargs='+',default=[42],type=int)
    parser.add_argument('--smoke',action='store_true')
    opt=parser.parse_args()
    export(opt.seeds,opt.smoke)
