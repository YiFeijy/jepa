"""Build extra bulk-only observation pools. No labels are imputed from other platforms."""
from bulk_chem import C,OUT,IDS,RAW,EXP,ROOT,MVP_DIR
from src.kconfig import P_CCLE_RAW,P_SIG,P_HMS,P_LINCS_E,P_PRISM19,P_CTRP
from src.kdata import sha256_file
import pandas as pd
import numpy as np
import json
from pathlib import Path
from collections import Counter

files=set()
def read(p,cols=None):
    files.add(p)
    return pd.read_parquet(p,columns=cols)
def csv(p,**kw):
    files.add(p)
    return pd.read_csv(p,**kw)

def setup():
    global cells,drug,old,cat,base,counts
    counts=[]
    old=np.load(ROOT/'cache_kfunc/common.npz')
    base=pd.Index(old['mids'])
    names=csv(P_CCLE_RAW,nrows=0).columns
    header={s.split('(')[-1].rstrip(')'):s for s in names if s.endswith(')')}
    cols=[header[g] for g in old['genes']]
    cc=csv(P_CCLE_RAW,usecols=[names[0],*cols],index_col=0)[cols].dropna()
    cc=cc.loc[np.isfinite(cc.to_numpy()).all(1)]
    assert cc.index.is_unique
    cells=base.append(cc.index.difference(base))
    cc=cc.loc[cells].to_numpy('f')
    np.testing.assert_allclose(cc[:len(base)],old['cc'])
    cat=read(C/'catalog.parquet')
    drug=pd.Index(cat.inchikey)
    # Keep the frozen group IDs. Do not introduce a new bridge between two old groups.
    legacy=cat.dropna(subset=['split_group_id'])
    single=legacy.groupby('merged').split_group_id.nunique()
    mapping=legacy.drop_duplicates('merged').set_index('merged').split_group_id
    cat['guard']=cat.split_group_id.fillna(cat.merged.map(mapping)).fillna(cat.merged)
    bridge=cat.split_group_id.isna() & cat.merged.isin(single[single>1].index)
    cat.loc[bridge,'guard']='EXCLUDE'
    print('candidate CCLE, structures, withheld bridges',len(cc),len(cat),bridge.sum())
    groups=pd.Index(old['groups'])
    groups=groups.append(pd.Index(cat.guard.unique()).difference(groups))
    np.savez(C/'features.npz',cc=cc,cells=cells.to_numpy(str),groups=groups.to_numpy(str),
             drugs=drug.to_numpy(str),group=groups.get_indexer(cat.guard),genes=old['genes'])

def save(name,df,target,precision=6,extra=False,expression=None):
    # target shape may differ by source. Retain native units in the cache.
    a=cells.get_indexer(df.ModelID)
    b=drug.get_indexer(df.inchikey)
    dose=df.dose_uM.to_numpy(float)
    ok=(a>=0)&(b>=0)&(cat.guard.to_numpy()[b]!='EXCLUDE')&np.isfinite(dose)&(dose>0)
    val=df[target].to_numpy(float)
    ok &= np.isfinite(val).all(1)
    if extra:ok &= a>=len(base)
    frame=pd.DataFrame(dict(c=a[ok],d=b[ok],dose=dose[ok].round(precision)))
    assert (frame.dose>0).all()
    if expression is None:
        for i,k in enumerate(target):frame[k]=val[ok,i]
        keys=['c','d','dose']
        if 'max_uM' in target:keys.append('max_uM')
        frame=frame.groupby(keys,sort=True,as_index=False).mean(numeric_only=True)
        y=frame[target].to_numpy('f')
    else:
        y=expression[ok].astype('f')
        assert np.isfinite(y).all()
    info=dict(source=name,candidates=len(df),cell_match=sum(a>=0),structure_match=sum(b>=0),
              retained=len(frame),cells=frame.c.nunique(),drugs=frame.d.nunique())
    counts.append(info)
    print(info,flush=True)
    np.savez(C/(name+'.npz'),c=frame.c.to_numpy('i'),d=frame.d.to_numpy('i'),
             dose=frame.dose.to_numpy('f'),y=y)
    return frame

def ctrp():
    root=MVP_DIR/'data/unpacked/CTRPv2_2015'
    data=csv(root/'v20.data.per_cpd_post_qc.txt',sep='\t',usecols=['experiment_id','master_cpd_id','cpd_conc_umol','cpd_avg_pv']).dropna()
    line=read(IDS/'ctrpv2_cells_v3.parquet')
    exp=csv(root/'v20.meta.per_experiment.txt',sep='\t')
    cell=exp.merge(line.loc[line.has_ccle_rna,['master_ccl_id','ModelID']],on='master_ccl_id').set_index('experiment_id').ModelID
    assert cell.groupby(level=0).nunique().max()==1
    cell=cell[~cell.index.duplicated()]
    mol=read(IDS/'ctrpv2_compounds_v3.parquet').query('std_status=="ok"').set_index('master_cpd_id').inchikey
    data['ModelID']=data.experiment_id.map(cell)
    data['inchikey']=data.master_cpd_id.map(mol)
    data['dose_uM']=data.cpd_conc_umol
    # Verify the excluded slice against the old native data.
    legacy=read(P_CTRP,['ModelID','inchikey','dose_uM','pv'])
    x=data.loc[data.ModelID.isin(base)].copy()
    x['dose_uM']=x.dose_uM.round(6)
    ref=x.groupby(['ModelID','inchikey','dose_uM'],as_index=False).cpd_avg_pv.mean()
    check=legacy.merge(ref)
    assert len(check)==len(ref)==len(legacy)
    print("legacy CTRP label discrepancy after unique experiment key",int((abs(check.pv-check.cpd_avg_pv.clip(0,2))>1e-6).sum()))
    save('ctrp_extra',data,['cpd_avg_pv'],extra=True)
    with np.load(C/'ctrp_extra.npz') as a:out=dict(a)
    out['y']=out['y'].clip(0,2)
    np.savez(C/'ctrp_extra.npz',**out)

def prism():
    p=read(P_PRISM19,['ModelID','inchikey','dose','lfc']).rename(columns={'dose':'dose_uM'})
    save('secondary_extra',p,['lfc'],5,True)
    # Recover raw secondary columns filtered by earlier benchmark-specific inclusion.
    folder19=RAW/'PRISM_19Q4'
    panel=read(IDS/'prism19_compounds_v3.parquet').query('std_status=="ok"').copy()
    labels=csv(folder19/'secondary-screen-cell-line-info.csv')
    labels=labels[labels.passed_str_profiling & labels.depmap_id.notna()].set_index('row_name').depmap_id
    matrix=csv(folder19/'secondary-screen-replicate-collapsed-logfold-change.csv',index_col=0)
    matrix=matrix.loc[matrix.index.intersection(labels.index)]
    matrix=matrix.groupby(labels.reindex(matrix.index)).mean()
    novel=panel.loc[~panel.inchikey.isin(p.inchikey.unique())].copy()
    # Prefer technical redos where available for a matched structure and dose.
    novel['r5']=novel.dose.round(5)
    mat=matrix.loc[:,novel.column_name].to_numpy()
    i,j=np.where(np.isfinite(mat))
    frame=novel.iloc[j][['inchikey','dose','screen_id','r5']].reset_index(drop=True)
    frame['lfc']=mat[i,j]
    frame['ModelID']=matrix.index.to_numpy()[i]
    frame['redo']=frame.screen_id.eq('MTS010')
    redo=frame.groupby(['ModelID','inchikey','r5']).redo.transform('max')
    frame=frame.loc[frame.redo.eq(redo)].rename(columns={'dose':'dose_uM'})
    save('secondary_new_drugs',frame,['lfc'],5)
    del p,matrix,mat,frame
    # Extended Primary includes the legacy primary. Never stack the two releases.
    folder=RAW/'PRISM_24Q2'
    m=csv(next(folder.glob('*Extended*List*')))
    x=csv(next(folder.glob('*Extended*Data*')),index_col=0)
    assert x.index.is_unique and x.columns.is_unique
    ids=read(C/'brd.parquet')
    def unique_map(a):
        keep=a.groupby('broad_id').inchikey.nunique()
        return a.drop_duplicates('broad_id').set_index('broad_id').inchikey.loc[keep[keep==1].index]
    exact=unique_map(ids)
    prefix=unique_map(ids.assign(broad_id=ids.broad_id.str[:13]))
    m=m.loc[~m.IDs.duplicated(False)].copy()
    b=m.IDs.str[4:]
    m['inchikey']=b.map(exact)
    fallback=~b.isin(ids.broad_id)
    m.loc[fallback,'inchikey']=b[fallback].str[:13].map(prefix)
    wh=csv(RAW/'PRISM_19Q4/primary-screen-cell-line-info.csv')
    allowed=set(wh.loc[wh.passed_str_profiling,'depmap_id'])
    for tag,select in [('primary19',m.screen=='REP.PRIMARY'),('primary24',m.screen!='REP.PRIMARY')]:
        z=m[select].set_index('IDs')
        a=x.loc[x.index.intersection(z.index)]
        if tag=='primary19':a=a.loc[:,a.columns.isin(allowed)]
        ii,jj=np.where(np.isfinite(a.to_numpy()))
        aligned=z.loc[a.index]
        df=pd.DataFrame(dict(ModelID=a.columns.to_numpy()[jj],inchikey=aligned.inchikey.to_numpy()[ii],
                             dose_uM=aligned.dose.to_numpy()[ii],lfc=a.to_numpy()[ii,jj]))
        print(tag,len(z),z.inchikey.notna().sum(),flush=True)
        save(tag,df,['lfc'],6)
    m[['IDs','screen','inchikey','dose']].to_parquet(C/'primary_keys.parquet',index=False)

def other():
    gr=read(EXP/'bulk_audit/GR_small_molecule_audit.parquet')
    save('hafner',gr,['rcc','gr'])
    for name in ('GDSC1','GDSC2'):
        g=read(P_SIG.parent/(name+'_raw_reconstructed.parquet'))
        g=g[(g.mapping_tier=='strict_unique_inchikey27')&(g.MAX_CONC>g.MIN_CONC)].copy()
        g['dose_uM']=g.MIN_CONC
        g['max_uM']=g.MAX_CONC
        save(name,g,['AUC','max_uM'],10)
    s=read(P_SIG,['time_h','dose_uM','ModelID','inchikey'])
    files.add(P_LINCS_E)
    E=np.load(P_LINCS_E,mmap_mode='r')
    for h in [3,6,48]:
        sel=s.time_h.eq(h)
        save('lincs'+str(h),s[sel],[],7,expression=E[sel])
    h=read(P_HMS)
    p=MVP_DIR/'data/analysis_20261106/hms_lincs_landmark_expression.npz'
    files.add(p)
    a=np.load(p)
    np.testing.assert_array_equal(a['gene_id'].astype(str),old['genes'])
    sig=pd.Index(a['sig_id'].astype(str))
    for time,k in [('3','signature_ids_3h'),('24','sig_id')]:
        idx=sig.get_indexer(h[k])
        valid=idx>=0
        g=h[valid].copy()
        key=['ModelID','inchikey','dose_uM']
        bins=g.groupby(key,sort=True)
        u=bins.ngroup().to_numpy()
        expr=np.zeros((len(bins),978),'d')
        np.add.at(expr,u,a['expression_z'][idx[valid]])
        expr/=np.bincount(u)[:,None]
        save('hms'+time,bins.size().reset_index(),[],6,expression=expr)
        if time=='24':
            pair=np.load(ROOT/'cache_kfunc/paired.npz')
            print('HMS aligned',len(expr),len(pair['expr']))
if __name__=='__main__':
    setup()
    ctrp()
    prism()
    other()
    pd.DataFrame(counts).to_csv(OUT/'source_inventory.csv',index=False)
    (OUT/'source_hashes.json').write_text(json.dumps({str(p.relative_to(MVP_DIR.parent)):sha256_file(p) for p in sorted(files)},indent=2))
