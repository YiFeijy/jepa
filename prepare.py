import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='2'
from pathlib import Path
import json,time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from src.data_splits import (load_dual_endpoint_dataset, build_fold_split,
                             _compute_capped_cell_weights,_compute_capped_curve_weights)
from src.config import EXPECTED_SHA256,QUADRANTS
from src.priors import build_endpoint_priors,attach_cell_similarity_meta

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out'
OLD=ROOT.parent/'工作四_双终点自适应残差对比实验_20261216'/'outputs'
C=ROOT/'cache'
C.mkdir(exist_ok=True)

def norm(x,idx):
    z=x[idx].astype('d')
    std=z.std(0)
    return z.mean(0).astype('f'),np.where(std>1e-6,std,1).astype('f')

def links(t,r,ti,ri,own):
    # Interpolate using distinct doses on the same exact molecule x cell training curve.
    n=200000
    def key(x):return x.cell_idx*n+x.drug_idx
    a,b=key(t),key(r)
    assert max(t.drug_idx.max(),r.drug_idx.max())<n
    dos=np.log10(r.dose_uM.astype('d'))
    target=np.log10(t.dose_uM.astype('d'))
    assert max(abs(dos).max(),abs(target).max())<20
    src=np.rec.fromarrays([b[ri],dos[ri]])
    # First replicate by frozen row order for a tied knot. Retain all rows for supervision.
    grid,idx=np.unique(src,return_index=True)
    rows=ri[idx]
    query=np.rec.fromarrays([a[ti],target[ti]])
    low=np.searchsorted(grid,query,side='left' if own else 'right')-1
    high=np.searchsorted(grid,query,side='right' if own else 'left')
    lo=rows[low.clip(0,len(rows)-1)]
    hi=rows[high.clip(0,len(rows)-1)]
    val=(low>=0)&(high<len(rows))&(a[ti]==b[lo])&(a[ti]==b[hi])&(target[ti]>=dos[lo])&(target[ti]<=dos[hi])
    i,l,h=ti[val],lo[val],hi[val]
    if own: assert np.all((target[i]>dos[l]) & (target[i]<dos[h]))
    assert np.isin(l,ri).all() and np.isin(h,ri).all() and len(i)
    gap=dos[h]-dos[l]
    frac=(target[i]-dos[l])/np.where(gap>0,gap,1)
    assert ((frac>=0)&(frac<=1)).all()
    return np.stack([i,l,h],1),np.stack([frac,gap,target[i]],1).astype('f')

def prepare(f):
    start=time.time()
    ts=[ds.e24,ds.ctrp]
    if f<5:
        sp=build_fold_split(ds,f)
        splits=[sp.idx_e24,sp.idx_ctrp]
        weights=[sp.weights_e24,sp.weights_ctrp]
        cells=sp.train_cells
        with np.load(OLD/f'splits/fold{f}.npz') as z:
            for t,split,w in zip(ts,splits,weights):
                for k,v in split.items():assert np.array_equal(z[t.name+'_'+k],v)
                np.testing.assert_allclose(w,z['weights_'+t.name])
            assert np.array_equal(cells,z['train_cells'])
    else:
        splits=[{'train':np.arange(len(t.y))} for t in ts]
        weights=[_compute_capped_cell_weights(ts[0].cell_idx),_compute_capped_curve_weights(ts[1].cell_idx,ts[1].drug_idx)]
        cells=np.arange(len(ds.cell_mids))
    idx=[s['train'] for s in splits]
    drugs=np.unique(np.concatenate([t.drug_idx[i] for t,i in zip(ts,idx)]))
    dd=np.concatenate([t.log_dose[i] for t,i in zip(ts,idx)]).astype('d')
    cm,cs=norm(ds.cell_raw_ccle,cells)
    dm,dsd=norm(ds.chem_dense_raw,drugs)
    cc=np.clip((ds.cell_raw_ccle-cm)/cs,-5,5)
    params=dict(cc_mean=cm,cc_sd=cs,dense_mean=dm,dense_sd=dsd,dose_mean=np.float32(dd.mean()),dose_sd=np.float32(dd.std()))
    audit={'fold':f}
    for j,t in enumerate(ts):
        i=idx[j]
        for k,v in splits[j].items():params[f'{j}_{k}']=v
        params[f'{j}_weight']=weights[j].astype('f')
        audit[t.name+'_train']=len(i)
        for b in range(2):
            ab,pos=links(t,ts[b],i,idx[b],j==b)
            params[f'links{j}{b}']=ab
            params[f'pos{j}{b}']=pos
            audit[f'{j}_from_{b}']=len(ab)
            audit[f'{j}_from_{b}_exact']=int((ab[:,1]==ab[:,2]).sum())
        # Recompute from training rows only; never write to the reference study.
        p=build_endpoint_priors(t,i,len(ds.cell_mids))
        for w in [p.cond_donor_weights,p.drug_donor_weights]:
            assert not w[np.arange(len(t.y)),t.cell_idx].any()
            assert not w[:,np.setdiff1d(np.arange(len(ds.cell_mids)),np.unique(t.cell_idx[i]))].any()
        params[f'{j}_meta']=attach_cell_similarity_meta(p,t.cell_idx,cc,cells,True)
        params[f'{j}_mu']=p.mu0
        params[f'{j}_sd']=np.float32(p.scale)
        for b,x in enumerate([p.dB_cond,p.dB_drug,p.dB_cell]):
            y=(x/p.scale).astype('float16')
            assert np.isfinite(y).all()
            np.save(C/f'f{f}_{j}_{b}.npy',y)
        del p,x,w,y
        print(f,j,audit,round(time.time()-start,2),flush=True)
    np.savez(C/f'f{f}.npz',**params)
    (OUT/f'audit_{f}.json').write_text(json.dumps(audit,indent=2))
    return audit

if __name__=='__main__':
    ds=load_dual_endpoint_dataset(verify_hashes=True)
    print('sha256 OK',flush=True)
    (OUT/'inputs.json').write_text(json.dumps(EXPECTED_SHA256,indent=2))
    np.savez(C/'common.npz',chem=np.column_stack([ds.chem_r2_l2,ds.chem_r4_l2,ds.chem_dense_raw]),
             cc=ds.cell_raw_ccle,genes=ds.gene_ids,mids=ds.cell_mids,drugs=ds.union_inchikeys,groups=ds.union_groups)
    for j,t in enumerate([ds.e24,ds.ctrp]):
        np.save(C/f'y{j}.npy',t.y)
        np.savez(C/f'rows{j}.npz',cell=t.cell_idx,drug=t.drug_idx,dose=t.dose_uM,ld=t.log_dose,
                 group=t.group_idx,row=t.source_row,hiq=t.is_hiq)
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('fork')) as pool:
        stats=list(pool.map(prepare,[0,1,2,5,3,4]))
    (OUT/'coverage.json').write_text(json.dumps(sorted(stats,key=lambda x:x['fold']),indent=2))
