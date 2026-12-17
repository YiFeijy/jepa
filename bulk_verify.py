"""Validate the input snapshots and check outer-fold predictions against the original control."""
from bulk_report import OUT,k,bulk,ARMS,folder,read
from bulk_split import C,K,MVP_DIR
from src.kdata import sha256_file
import numpy as np
import pandas as pd

def inputs():
    old=read(OUT/'source_hashes.json')
    for p,digest in old.items():assert sha256_file(MVP_DIR.parent/p)==digest,p
    files=read(OUT/'input_hashes.json')
    for name,digest in files.items():
        path=C/(name+'.npz' if name in bulk.NAMES else name)
        assert sha256_file(path)==digest,name
    assert sha256_file(C/'extra_expression.npz')==(OUT/'extra_expression.sha256').read_text().strip()
    for f,digest in read(OUT/'joint_hashes.json').items():
        assert sha256_file(C/f'joint_f{f}.npz')==digest
    print('SHA-256 OK',len(old),'source files',len(files),'auxiliary files and six extra query sets',flush=True)
    for name,mod in ARMS.items():
        token=mod.signature()
        for f in range(6):
            d=folder(name,f)
            if (d/'done.json').exists():
                run=read(d/'done.json')
                assert run['signature']==token
                assert run['arm']==name and run['fold']==f and run['seed']==42
            if name in ('pairs','all','joint'):
                assert (folder('bulk',f)/'pretrain.pt').is_file()

def results():
    key=['arm','path','quadrant','endpoint']
    a=pd.read_csv(k.OUT/'summary.csv').query('arm=="k4"').set_index(key).sort_index()
    b=pd.read_csv(OUT/'summary.csv').query('arm=="k4"').set_index(key).sort_index()
    pd.testing.assert_frame_equal(a[b.columns],b,atol=1.e-7)
    z=pd.read_csv(OUT/'scores.csv')
    assert z.groupby(['quadrant','fold','endpoint']).n.nunique().max()==1
    assert len(z)==len(ARMS)*2*5*4*5
    w=pd.read_csv(OUT/'ranking_folds.csv')
    assert w.groupby(['quadrant','fold','endpoint']).n_groups.nunique().max()==1
    assert w.mean_rho.isna().equals(w.n_groups.eq(0))
    assert w.loc[w.n_groups>0,"mean_rho"].abs().le(1.).all()
    active=read(OUT/'active.json')
    assert active['all']['rows']==active['k4']['rows']+int(pd.read_csv(OUT/'source_inventory.csv').query('source!="hms24"').retained.sum())+int(pd.read_csv(OUT/'extra_expression.csv').query('fold==5').used.sum())
    print('K4 summary, sample sizes, ranking and dataset totals OK')
if __name__=='__main__':
    inputs()
    results()
