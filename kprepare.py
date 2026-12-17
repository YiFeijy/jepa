"""Build an isolated, fold-local 978 + 4 dataset. No source assays are mixed in interpolation."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import json, multiprocessing as mp, hashlib
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import numpy as np
import pandas as pd
from prepare import norm, links, ROOT
from src.kdata import (build_kfunc_fold_split,load_kfunc_dataset,
                       _compute_capped_cell_weights,compute_per_assay_curve_weights)
from src.kconfig import (P_HMS,P_ARRAYS_GENE,EXPECTED_SHA256,GRID_TO_FUNC_DIMS,
                         OUT_DIR as OUT,QUADRANTS,PROJECT_DIR)
from src.priors import build_endpoint_priors,attach_cell_similarity_meta

C=ROOT/'cache_kfunc'

def version():
    sha=hashlib.sha256()
    for file in ('kprepare.py','prepare.py','src/kdata.py','src/kconfig.py','src/priors.py'):
        sha.update((ROOT/file).read_bytes())
    return sha.hexdigest()

def paired_hms(t):
    raw=pd.read_parquet(P_HMS)
    with np.load(P_ARRAYS_GENE,allow_pickle=False) as arr:
        ids=pd.Index(arr['library_condition_id'].astype(str))
        idx=ids.get_indexer(raw.library_condition_id)
        assert ids.is_unique and raw.library_condition_id.is_unique and idx.min()>=0
        np.testing.assert_allclose(arr['count72'][idx].ravel(),raw.relative_cell_count)
        expr=arr['expression_z24'][idx].astype('f')
        w=arr['condition_weight'][idx].ravel()
    keys=['ModelID','inchikey','split_group_id','r5']
    group=raw.assign(r5=raw.dose_uM.round(5)).groupby(keys,sort=True)
    cond=group.agg({'dose_uM':'mean','relative_net_growth':'mean','biological_condition_group':'nunique'}).reset_index()
    ix=np.flatnonzero(t.assay==2)
    assert len(cond)==len(ix)==3133 and (cond.biological_condition_group==1).all()
    assert np.array_equal(cond.ModelID,t.model_id[ix]) and np.array_equal(cond.inchikey,t.inchikey[ix])
    np.testing.assert_allclose(cond.dose_uM,t.dose_uM[ix])
    np.testing.assert_allclose(cond.relative_net_growth,t.y[ix,3])
    g=group.ngroup().to_numpy()
    np.testing.assert_allclose(np.bincount(g,w),1,rtol=1e-5)
    out=np.zeros((len(ix),978),'f')
    np.add.at(out,g,expr*w[:,None])
    assert np.isfinite(out).all()
    np.savez(C/'paired.npz',expr=out,idx=ix,library=raw.library_condition_id.to_numpy(str),
             raw_to_cond=g,weight=w)
    return out

def build_priors(t,idx,cc,cells,j,f,z):
    # Compute on each platform's observed labels exclusively. Two HMS columns share donor metadata.
    meta=np.zeros((len(t.y),12),'f')
    banks=[np.zeros(t.y.shape,'f2') for _ in range(3)]
    mu=np.zeros(t.y.shape[1],'f')
    sd=np.zeros_like(mu)
    for assay,dims in enumerate(GRID_TO_FUNC_DIMS if j else [tuple(range(978))]):
        rows=np.flatnonzero(t.assay==assay) if j else np.arange(len(t.y))
        cols=np.arange(dims[0],dims[-1]+1)
        sl=slice(rows[0],rows[-1]+1)
        assert np.array_equal(rows,np.arange(sl.start,sl.stop))
        train=idx[(idx>=sl.start)&(idx<sl.stop)]-sl.start
        sub=SimpleNamespace(**{field:getattr(t,field)[sl] for field in ('cell_idx','drug_idx','group_idx','log_dose')},
                            y=t.y[sl,cols[0]:cols[-1]+1],name='e24' if not j else 'ctrp')
        p=build_endpoint_priors(sub,train,len(cc))
        mu[cols]=p.mu0
        sd[cols]=sub.y[train].std(0,dtype='d') if j else p.scale
        assert (sd[cols]>1e-6).all()
        for donors in (p.cond_donor_weights,p.drug_donor_weights):
            assert not donors[np.arange(len(rows)),sub.cell_idx].any()
            assert not donors[:,np.setdiff1d(np.arange(len(cc)),np.unique(sub.cell_idx[train]))].any()
        meta[sl]=attach_cell_similarity_meta(p,sub.cell_idx,cc,cells,True)
        for i,b in enumerate((p.dB_cond,p.dB_drug,p.dB_cell)):
            banks[i][sl,cols[0]:cols[-1]+1]=b/sd[cols]
        del p,b,donors
    for i,a in enumerate(banks):
        assert np.isfinite(a).all()
        np.save(C/f'f{f}_{j}_{i}.npy',a)
    z[f'{j}_meta']=meta
    z[f'{j}_mu']=mu
    z[f'{j}_sd']=sd

def fold(f):
    e,t=ds.e24,ds.func
    if f<5:
        sp=build_kfunc_fold_split(ds,f)
        splits=(sp.idx_e24,sp.idx_func)
        weights=(sp.weights_e24,sp.weights_func)
        cells=sp.train_cells
    else:
        splits=[dict(train=np.arange(len(x.y))) for x in (e,t)]
        weights=(_compute_capped_cell_weights(e.cell_idx),
                 compute_per_assay_curve_weights(t.cell_idx,t.drug_idx,t.assay))
        cells=np.arange(len(ds.cell_mids))
    ei,fi=[s['train'] for s in splits]
    z={}
    for j,s in enumerate(splits):
        for k,v in s.items():z[f'{j}_{k}']=v
        z[f'{j}_weight']=weights[j]
    drugs=np.union1d(e.drug_idx[ei],t.drug_idx[fi])
    dose=np.r_[e.log_dose[ei],t.log_dose[fi]].astype('d')
    cm,cs=norm(ds.cell_raw_ccle,cells)
    dm,dsd=norm(ds.chem_dense_raw,drugs)
    cc=np.clip((ds.cell_raw_ccle-cm)/cs,-5,5)
    z.update(cc_mean=cm,cc_sd=cs,dense_mean=dm,dense_sd=dsd,dose_mean=np.float32(dose.mean()),dose_sd=np.float32(dose.std()))
    stats=dict(fold=f,expression=len(ei),func=len(fi))
    # Each expression query has up to three independent dose brackets, one per assay.
    grid=np.zeros((len(e.y),3,2),dtype=np.int64)
    pos=np.zeros((len(e.y),3,3),'f')
    ok=np.zeros((len(e.y),3),'f')
    own=[];ownpos=[]
    for a in range(3):
        sub=fi[t.assay[fi]==a]
        stats[f'assay{a}']=len(sub)
        ix,p=links(e,t,ei,sub,False)
        grid[ix[:,0],a]=ix[:,1:]
        pos[ix[:,0],a]=p
        ok[ix[:,0],a]=1
        ii,pp=links(t,t,sub,sub,True)
        own.append(ii);ownpos.append(pp)
        if a==2:
            start=np.flatnonzero(t.assay==2)[0]
            he=hms[sub-start]
            z.update(hms_rows=sub,hms_expr=he,hms_mu=he.mean(0,dtype='d').astype('f'),
                     hms_sd=np.float32(np.sqrt(he.var(0,dtype='d').mean())))
    q=np.flatnonzero(ok.any(1))
    # Pad absent platforms with a valid training pair of the same platform, then mask it.
    for a in range(3):grid[ok[:,a]==0,a]=grid[np.flatnonzero(ok[:,a])[0],a]
    z.update(eq=q,knots=grid[q],pos=pos[q],available=ok[q])
    z['eown'],z['eop']=links(e,e,ei,ei,True)
    z['frev'],z['frp']=links(t,e,fi,ei,False)
    z['fown'],z['fop']=np.concatenate(own),np.concatenate(ownpos)
    stats.update(cross_e=len(q),cross_f=len(z['frev']),all_three=int((ok.sum(1)==3).sum()))
    print('geometry',stats,flush=True)
    for j,x in enumerate((e,t)):
        build_priors(x,splits[j]['train'],cc,cells,j,f,z)
        print('priors',f,j,flush=True)
    np.savez(C/f'f{f}.npz',**z)
    return stats

if __name__=='__main__':
    C.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    token=version()
    (C/'ready.json').write_text('{}')
    ds=load_kfunc_dataset(verify_hashes=True)
    print('verified nine hashes',flush=True)
    hms=paired_hms(ds.func)
    np.savez(C/'common.npz',chem=np.column_stack([ds.chem_r2_l2,ds.chem_r4_l2,ds.chem_dense_raw]),
             cc=ds.cell_raw_ccle,genes=ds.gene_ids,mids=ds.cell_mids,drugs=ds.union_inchikeys,groups=ds.union_groups)
    for j,t in enumerate((ds.e24,ds.func)):
        np.save(C/f'y{j}.npy',t.y)
        np.savez(C/f'rows{j}.npz',cell=t.cell_idx,drug=t.drug_idx,dose=t.dose_uM,ld=t.log_dose,
                 group=t.group_idx,row=t.source_row,hiq=t.is_hiq,assay=t.assay,mask=t.mask if j else np.ones((len(t.y),1),'f'))
    with ProcessPoolExecutor(6,mp_context=mp.get_context('fork')) as pool:
        stats=list(pool.map(fold,range(6)))
    assert token==version()
    pd.DataFrame(stats).to_csv(OUT/'coverage.csv',index=False)
    (C/'ready.json').write_text(json.dumps(dict(version=token,sources=EXPECTED_SHA256)))
