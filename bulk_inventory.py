"""Track remaining candidate gaps independently of the fitted models."""
from bulk_chem import RAW,IDS,C,OUT
from src.kconfig import P_SIG,P_HMS
import pandas as pd
import numpy as np

def inventory():
    old=pd.read_parquet(P_SIG)
    cols=['nsample','is_hiq','pert_dose','pert_dose_unit','pert_time','pert_time_unit','qc_pass','pert_id','sig_id','pert_type','cell_iname']
    x=pd.read_csv(RAW/'LINCS_2020/siginfo_beta.txt',sep='\t',usecols=cols,low_memory=False)
    c=pd.read_parquet(IDS/'lincs2020_cells_v3.parquet')
    d=pd.read_parquet(IDS/'lincs2020_compounds_v3.parquet')
    feat=np.load(C/'features.npz')
    cells=c.loc[c.ModelID.isin(feat['cells']),'cell_iname']
    drugs=d.loc[d.inchikey.isin(feat['drugs'])&(d.std_status=='ok'),'pert_id']
    hms=pd.read_parquet(P_HMS)
    dup=set(hms.sig_id)|set(hms.signature_ids_3h)
    stages=[]
    for key,sel in [
            ('compound',x.pert_type.eq('trt_cp')),('QC',x.qc_pass.eq(1)),
            ('positive_uM',x.pert_dose_unit.eq('uM')&(pd.to_numeric(x.pert_dose,errors='coerce')>0)),
            ('hours',x.pert_time_unit.eq('h')),('CCLE',x.cell_iname.isin(cells)),
            ('structure',x.pert_id.isin(drugs)),
            ('exclude_HMS',~x.sig_id.isin(dup))]:
        x=x.loc[sel.loc[x.index]]
        stages.append([key,len(x),x.sig_id.isin(old.sig_id).sum()])
    x=x.merge(d[['pert_id','inchikey']]).merge(c[['cell_iname','ModelID']])
    x['dose_round']=x.pert_dose.round(5)
    keys=['ModelID','inchikey','dose_round','pert_time']
    x=x.sort_values(['nsample','is_hiq','sig_id'],ascending=[False,False,True])
    extra=x.drop_duplicates(keys)
    extra.loc[~extra.sig_id.isin(old.sig_id)].to_parquet(C/"candidate_expression.parquet",index=False)
    print('unique outside original',extra[~extra.sig_id.isin(old.sig_id)].groupby(['pert_time',extra.nsample.ge(2).rename('repeated')]).size())
    extra[~extra.sig_id.isin(old.sig_id)].groupby(['pert_time',extra.nsample.ge(2).rename('repeated')]).size().rename('conditions').to_csv(OUT/'lincs_remaining.csv')
    for key,select in [('replicated',x.nsample>=2),('3_6_24_48h',x.pert_time.isin([3,6,24,48])),('unique',~x.duplicated(keys))]:
        x=x[select.loc[x.index]]
        stages.append([key,len(x),x.sig_id.isin(old.sig_id).sum()])
    print(stages,flush=True)
    pd.DataFrame(stages,columns=['stage','rows','in_frozen_expression']).to_csv(OUT/'lincs_funnel.csv',index=False)
    assert set(x.sig_id)==set(old.sig_id)
    p=pd.read_parquet(C/'primary_keys.parquet')
    p['mapped']=p.inchikey.notna()
    p.groupby('screen').mapped.agg(['size','sum']).rename(columns={'size':'candidate_entries','sum':'mapped'}).to_csv(OUT/'primary_mapping.csv')
if __name__=='__main__':inventory()
