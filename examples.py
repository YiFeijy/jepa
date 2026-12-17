"""Check the portable models on identical, exact-dose queries. Do not score these training examples."""
from export import CACHE,DST,raw_examples
from predict import predict,tensors
import numpy as np
import torch
from pathlib import Path
torch.set_num_threads(2)

def run():
    cc,chem,meta=raw_examples()
    f=np.load(CACHE/'f5.npz')
    e,v=[np.load(CACHE/f'rows{j}.npz') for j in (0,1)]
    idx=f['links01']
    exact=idx[idx[:,1]==idx[:,2]]
    i,k=exact[:6,:2].T
    for name in ['cell','drug','dose']:assert np.array_equal(e[name][i],v[name][k])
    c=e['cell'][i];d=e['drug'][i]
    x=dict(ccle=cc[c],chem=chem[d],dose_uM=e['dose'][i])
    data=dict(x,model_id=meta['mids'][c],inchikey=meta['drugs'][d])
    for j,(key,ix) in enumerate(zip('ev',(i,k))):
        data[key+'_meta']=f[f'{j}_meta'][ix]
        data[key+'_priors']=np.stack([np.load(CACHE/f'f5_{j}_{b}.npy',mmap_mode='r')[ix] for b in range(3)],1).astype('f')
    np.savez(DST/'example_history.npz',**data)
    for prefix in ('masked_',''):
        net=torch.jit.load(str(DST/f'{prefix}prior.ts')).eval()
        xargs=tensors(**dict(ccle=x['ccle'],chem=x['chem'],dose=x['dose_uM']))
        pri=[torch.from_numpy(data[k]) for k in ['e_meta','e_priors','v_meta','v_priors']]
        a,b=net(*xargs,*pri)
        np.savez(DST/f'{prefix}example_history_output.npz',expression24=a.numpy(),ctrp_pv72=b.numpy())
        for p,q in zip(predict(*xargs,model=DST/f'{prefix}pure.ts'),net(*xargs,*[torch.zeros_like(v) for v in pri])):
            np.testing.assert_allclose(p,q.numpy(),atol=2e-5)
        print(prefix or 'base',a.shape,b.shape,'history fallback passed')
if __name__=='__main__':
    with torch.inference_mode():run()
