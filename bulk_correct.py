"""Rebuild full-fit CTRP training priors for the unique-experiment target."""
from types import SimpleNamespace
import numpy as np
from bulk_split import C,K
from src.priors import build_endpoint_priors,attach_cell_similarity_meta

def run():
    y=np.load(C/'ctrp_unique.npy')[:,None]
    i=np.arange(len(y))
    r=np.load(K/'rows1.npz')
    assert np.array_equal(i,np.flatnonzero(r['assay']==0))
    tb=SimpleNamespace(y=y,cell_idx=r['cell'][i],drug_idx=r['drug'][i],group_idx=r['group'][i],log_dose=r['ld'][i])
    z=np.load(K/'f5.npz')
    cc=np.clip((np.load(K/'common.npz')['cc']-z['cc_mean'])/z['cc_sd'],-5,5)
    p=build_endpoint_priors(tb,i,len(cc))
    meta=attach_cell_similarity_meta(p,tb.cell_idx,cc,np.arange(len(cc)))
    bank=np.stack([x[:,0]/p.scale for x in (p.dB_cond,p.dB_drug,p.dB_cell)],1).astype('f2')
    assert np.isfinite(bank).all()
    np.savez(C/'corrected.npz',y=y.ravel(),mu=p.mu0,sd=np.array([p.scale],'f'),meta=meta,bank=bank)
    print('corrected',len(y),p.mu0,p.scale)
if __name__=='__main__':run()
