"""Recompute predictions from stored checkpoints on CPU. Scores are recomputed from labels.
Read historical rows solely for the historical path, and average predictions before scoring.
"""
import os
for name in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='4'
import argparse,time
import numpy as np
import pandas as pd
import torch
from export import Model,raw_examples,ROOT,CACHE
from src.metrics import rowwise_pearson,evaluate_ctrp
from src.config import SEEDS,QUADRANTS

out=ROOT/'out'
dest=out/'ensemble'
dest.mkdir(exist_ok=True)
torch.set_num_threads(4)

@torch.inference_mode()
def replay(f,cc,chem):
    z=dict(np.load(CACHE/f'f{f}.npz'))
    net=Model('masked',SEEDS,f).eval()
    results=[];checks=[]
    for j in (0,1):
        t=dict(np.load(CACHE/f'rows{j}.npz'))
        y=np.load(CACHE/f'y{j}.npy',mmap_mode='r')
        indices=np.concatenate([z[f'{j}_{q}'] for q in QUADRANTS])
        banks=[np.load(CACHE/f'f{f}_{j}_{k}.npy',mmap_mode='r') for k in range(3)]
        stored=[dict(np.load(out/f'masked_f{f}_s{s}/test{j}.npz')) for s in SEEDS]
        assert all(np.array_equal(d['index'],indices) for d in stored)
        allp=np.zeros((2,len(indices),y.shape[1]),dtype='f')
        for start in range(0,len(indices),2048):
            sl=slice(start,start+2048)
            ix=indices[sl]
            x=[torch.from_numpy(b) for b in (cc[t['cell'][ix]],chem[t['drug'][ix]],t['dose'][ix])]
            meta=torch.from_numpy(z[f'{j}_meta'][ix])
            b=[torch.from_numpy(arr[ix]).float() for arr in banks]
            for head,s,score in zip(net.nets[j],SEEDS,stored):
                # Deliberately call the direct forward method before evaluating the prior branch.
                h=head.latent(*x)
                p=head.student.output[j](h)
                pure=head.unscale(p)
                prior=head.unscale(head.adapt(h,p,meta,*b)[0])
                if start==0:torch.testing.assert_close(head(*x),pure)
                for k,(key,pred) in enumerate([('pure',pure),('prior',prior)]):
                    v=pred.numpy()
                    allp[k,sl]+=v/len(SEEDS)
                    check=rowwise_pearson(y[ix],v) if j==0 else v.ravel()
                    old=score[key if j==0 else key+'_pred'][sl]
                    checks.append([f,j,s,key,len(ix),float(np.abs(check-old).mean()),float(np.abs(check-old).max())])
        offset=0
        for q in QUADRANTS:
            ix=z[f'{j}_{q}']
            sl=slice(offset,offset+len(ix));offset+=len(ix)
            for k,path in enumerate(('pure','prior')):
                a=allp[k,sl]
                if j==0:
                    pcc=rowwise_pearson(y[ix],a)
                    m=dict(e24_pcc=pcc.mean(),e24_mse=np.mean((a-y[ix])**2),e24_hiq_pcc=pcc[t['hiq'][ix]==1].mean())
                else:
                    m,_=evaluate_ctrp(y[ix],a,t['cell'][ix],t['drug'][ix],t['ld'][ix])
                results.append(dict(fold=f,path=path,quadrant=q,**m))
        # Keep scalar predictions and per-expression row scores, not redundant matrices.
        record={'row':t['row'][indices],'index':indices}
        for path,pred in zip(['pure','prior'],allp):
            if j==0:
                record[path]=np.concatenate([rowwise_pearson(y[ix],pred[i:i+2048])
                    for i in range(0,len(indices),2048) for ix in [indices[i:i+2048]]])
            else:record[path]=pred.ravel()
        np.savez(dest/f'f{f}_task{j}.npz',**record)
    a=pd.DataFrame(checks,columns=['fold','task','seed','path','n','mean_abs','max_abs'])
    print(f,'Mean abs discrepancy CPU vs GPU',a.groupby('task').mean_abs.mean().to_dict(),'max',a.max_abs.max(),flush=True)
    # TF32 evaluation vs CPU FP32. Limit on discrepancy of every batch's mean error.
    assert a.mean_abs.max()<.002 and np.isfinite(a.max_abs).all()
    a.to_csv(dest/f'check{f}.csv',index=False)
    d=pd.DataFrame(results)
    d.groupby(['fold','path','quadrant']).first().reset_index().to_csv(dest/f'fold{f}.csv',index=False)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--folds',type=int,nargs='+',default=list(range(5)))
    parser.add_argument('--wait',action='store_true')
    opt=parser.parse_args()
    cc,chem,_=raw_examples()
    for f in opt.folds:
        for _ in range(180):
            if all((out/f'masked_f{f}_s{s}/done.json').exists() for s in SEEDS):break
            if not opt.wait:raise RuntimeError('missing fold')
            time.sleep(5)
        replay(f,cc,chem)
    if len(opt.folds)==5:
        all_folds=pd.concat(pd.read_csv(dest/f'fold{f}.csv') for f in range(5))
        summary=all_folds.drop(columns='fold').groupby(['path','quadrant']).mean()
        summary.to_csv(out/'ensemble.csv')
        print(summary[['e24_pcc','ctrp_mae']])
