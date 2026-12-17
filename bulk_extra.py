"""Check the remaining QC-passing signature IDs and isolate the additional training rows."""
import numpy as np
import pandas as pd
import h5py
from bulk_split import C,K,OUT,RAW,QUADRANTS
from src.kconfig import P_SIG,P_LINCS_E
from src.kdata import sha256_file
import json

def run():
    extra=pd.read_parquet(C/'candidate_expression.parquet').reset_index(drop=True)
    x=np.load(C/'features.npz')
    ids=pd.read_parquet(P_SIG)
    assert not set(ids.sig_id)&set(extra.sig_id)
    keys=['ModelID','inchikey','dose_round','pert_time']
    assert not pd.concat([ids[keys],extra[keys]]).duplicated().any()
    sample=np.linspace(0,len(ids)-1,128,dtype=int)
    wanted=pd.concat([extra.sig_id,ids.sig_id.iloc[sample]])
    with h5py.File(RAW/'LINCS_2020/level5_beta_trt_cp_n720216x12328.gctx') as f:
        a=f['0/DATA/0/matrix']
        cols=pd.Index(f['0/META/ROW/id'].asstr()[:]).get_indexer(x['genes'])
        rows=pd.Index(f['0/META/COL/id'].asstr()[:]).get_indexer(wanted)
        assert min(cols)>=0 and min(rows)>=0 and len(np.unique(rows))==len(rows)
        y=np.empty((len(rows),978),'f')
        for i in range(0,len(a),2048):
            ix=np.flatnonzero((rows>=i)&(rows<i+2048))
            if len(ix):y[ix]=a[i:i+2048][rows[ix]-i][:,cols]
    np.testing.assert_array_equal(y[len(extra):],np.load(P_LINCS_E,mmap_mode='r')[sample])
    y=y[:len(extra)]
    print('finite and informative',np.isfinite(y).all(1).sum(),(y.std(1)>0).sum(),np.quantile(y.std(1),[0,.5,1]))
    c=pd.Index(x['cells']).get_indexer(extra.ModelID)
    d=pd.Index(x['drugs']).get_indexer(extra.inchikey)
    assert min(c)>=0 and min(d)>=0 and np.isfinite(y).all() and (y.std(1)>0).all()
    t=extra.pert_time.to_numpy(int)
    dose=extra.pert_dose.to_numpy('f')
    assert (dose>0).all()
    g=x['group'][d]
    r=[dict(np.load(K/f'rows{j}.npz')) for j in range(2)]
    bits=np.zeros(len(c),'uint8')
    counts=[]
    for f in range(6):
        mask=np.ones(len(c),bool)
        with np.load(K/f'f{f}.npz') as z:
            for j,table in enumerate(r if f<5 else []):
                q=lambda k:z[f'{j}_{k}']
                forbid=np.concatenate([q(k) for k in ('val',*QUADRANTS)])
                cells=table['cell'][np.r_[q('unseen_cell'),q('both_unseen')]]
                groups=table['group'][np.r_[q('unseen_drug'),q('both_unseen')]]
                pair=table['cell'][forbid]*100000+table['group'][forbid]
                mask &= ~np.isin(c,cells)&~np.isin(g,groups)&~np.isin(c*100000+g,pair)
        if f==5:assert mask.all()
        bits|=mask.astype('uint8')<<f
        for hour in np.unique(t):
            sel=mask&(t==hour)
            counts.append([f,hour,sel.sum(),len(set(c[sel])),len(set(d[sel])),int(extra.nsample[sel].min()) if sel.any() else 0])
        print(f,mask.sum(),flush=True)
    pd.DataFrame(counts,columns=['fold','hour','used','cells','structures','min_replicates']).to_csv(OUT/'extra_expression.csv',index=False)
    out=C/'extra_expression.npz'
    np.savez(out,c=c,d=d,t=t,dose=dose,y=y,bits=bits,ids=extra.sig_id.to_numpy(str))
    print('extra union',len(set(c)),len(set(d)),flush=True)
    (OUT/'extra_expression.sha256').write_text(sha256_file(out)+'\n')
if __name__=='__main__':run()
