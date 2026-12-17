"""Expand structure identities using the original V3 chemistry and group rules."""
from pathlib import Path
import sys,importlib,glob,hashlib
import pandas as pd
import numpy as np
from multiprocessing import Pool
from src.kconfig import MVP_DIR,P_DRUG_CAT,P_CHEM_RAW
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out_bulk'
C=ROOT/'cache_bulk'
V3=MVP_DIR/'工作一_第一周摸底_20261125/v2_clean'
IDS=V3/'outputs/01_identity_v3'
RAW=MVP_DIR/'data/raw'
EXP=MVP_DIR.parent/'5_扰动数据底座/终点扩展_20261217'
def standardize(seq):
    sys.path.insert(0,str(V3/'scripts'))
    return importlib.import_module('01_identity_v3').batch_standardize_smiles(seq)
def features(seq):
    sys.path.insert(0,str(MVP_DIR/'工作一_v3_全量引擎_20261125/engine'))
    return importlib.import_module('dataset_v3').compute_chem_features_v3(seq)
def run():
    C.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
    old=[pd.read_parquet(IDS/p) for p in ['lincs2020_compounds_v3.parquet','ctrpv2_compounds_v3.parquet','prism19_compounds_v3.parquet','hms_aligned_v3.parquet']]
    gr=pd.read_csv(EXP/'processed/GR/drugs.csv')
    pr=pd.read_csv(RAW/'PRISM_19Q4/primary-screen-replicate-collapsed-treatment-info.csv')
    raw=pd.concat([pr.smiles,gr.SMILES]).dropna().drop_duplicates()
    path=C/'standardized.parquet'
    if not path.exists():
        with Pool(10) as pool:
            new=pd.concat(pool.map(standardize,[pd.Series(chunk) for chunk in np.array_split(raw.values,50)]))
        new.to_parquet(path,index=False)
    new=pd.read_parquet(path)
    standardize(pd.Series(['C']))
    group,_=importlib.import_module('01_identity_v3').build_tautomer_connected_groups(old+[new])
    cols=['inchikey','inchikey14','std_smiles','split_group_id']
    existing=pd.concat([df.loc[df.std_status=='ok',cols] for df in old]).drop_duplicates()
    existing['merged']=existing.inchikey14.map(group)
    assert existing.merged.notna().all() and existing.groupby('split_group_id').merged.nunique().max()==1
    new=new[new.std_status=='ok'].copy()
    new['merged']=new.inchikey14.map(group)
    common=pd.concat([existing,new[['inchikey','inchikey14','std_smiles','merged']]],ignore_index=True)
    assert common.groupby('inchikey').merged.nunique().max()==1
    common=common.drop_duplicates('inchikey').reset_index(drop=True)
    cat=pd.read_parquet(P_DRUG_CAT)
    lookup=pd.Index(cat.inchikey).get_indexer(common.inchikey)
    sel=lookup<0
    print('total structures, for new feature extraction',len(common),sum(sel),flush=True)
    X=np.empty((len(common),3284),'f')
    X[~sel]=np.load(P_CHEM_RAW,mmap_mode='r')[lookup[~sel]]
    with Pool(10) as pool:
        X[sel]=np.concatenate(pool.map(features,np.array_split(common.std_smiles.values[sel],100)))
    assert np.isfinite(X).all() and (np.abs(X).sum(1)>0).all()
    np.save(C/'chem.npy',X)
    common.to_parquet(C/'catalog.parquet',index=False)
    pr=pr.merge(new[['raw_smiles','inchikey']],left_on='smiles',right_on='raw_smiles',how='inner')
    brd=pd.concat([pr[['broad_id','inchikey']],old[2][['broad_id','inchikey']],old[0][['pert_id','inchikey']].rename(columns={'pert_id':'broad_id'}),old[3][['pert_id','inchikey']].rename(columns={'pert_id':'broad_id'})]).dropna().drop_duplicates()
    brd=brd[brd.inchikey.isin(common.inchikey)]
    brd.to_parquet(C/'brd.parquet',index=False)
    print('done',len(brd),'new merged groups with multiple old groups',sum(existing.groupby('merged').split_group_id.nunique()>1))
if __name__=='__main__':run()
