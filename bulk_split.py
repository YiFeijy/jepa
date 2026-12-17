"""Apply the frozen K4 holdouts to all additional observations, irrespective of source/time."""
from bulk_chem import C,OUT,ROOT,RAW,MVP_DIR,IDS
from src.kconfig import P_CTRP,QUADRANTS
from src.kdata import sha256_file
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
K=ROOT/'cache_kfunc'
NAMES=('ctrp_extra','secondary_extra','secondary_new_drugs','primary19','primary24','hafner','GDSC1','GDSC2',
       'lincs3','lincs6','lincs48','hms3','hms24')

def correct():
    # Only the final all-data refit adopts unique experiment IDs. CV keeps matching K4 labels.
    p=MVP_DIR/'data/unpacked/CTRPv2_2015'
    cells=pd.read_parquet(IDS/'ctrpv2_cells_v3.parquet')
    exp=pd.read_csv(p/'v20.meta.per_experiment.txt',sep='\t').merge(cells[['master_ccl_id','ModelID']],on='master_ccl_id')
    exp=exp[exp.ModelID.isin(np.load(K/'common.npz')['mids'])]
    hits=exp.experiment_id.value_counts()
    assert exp.groupby('experiment_id').ModelID.nunique().max()==1
    drugs=pd.read_parquet(IDS/'ctrpv2_compounds_v3.parquet')
    raw=pd.read_csv(p/'v20.data.per_cpd_post_qc.txt',sep='\t',usecols=['experiment_id','master_cpd_id','cpd_conc_umol','cpd_avg_pv']).dropna()
    sl=raw[raw.experiment_id.isin(hits.index)].copy()
    sl['ModelID']=sl.experiment_id.map(exp.drop_duplicates('experiment_id').set_index('experiment_id').ModelID)
    sl['inchikey']=sl.master_cpd_id.map(drugs.set_index('master_cpd_id').inchikey)
    sl['dose_uM']=sl.cpd_conc_umol.round(6)
    sl['w']=sl.experiment_id.map(hits)
    sl['weighted']=sl.w*sl.cpd_avg_pv
    keys=['ModelID','inchikey','dose_uM']
    a=sl.groupby(keys,as_index=False).agg(equal=('cpd_avg_pv','mean'),weighted=('weighted','sum'),w=('w','sum'))
    base=pd.read_parquet(P_CTRP,columns=keys+['pv'])
    a=base.merge(a,how='left',on=keys,validate='1:1')
    np.testing.assert_allclose(a.pv,(a.weighted/a.w).clip(0,2),atol=1e-6)
    y=a.equal.clip(0,2).to_numpy('f')
    delta=abs(y-a.pv.to_numpy('f'))
    np.save(C/'ctrp_unique.npy',y)
    print('v20 duplicated metadata',len(exp)-len(hits),'changed',sum(delta>1e-6),'mean/max',delta.mean(),delta.max())
    (OUT/'ctrp_correction.json').write_text(json.dumps(dict(changed=int((delta>1e-6).sum()),mean_abs=float(delta.mean()),max_abs=float(delta.max()))))

def run():
    data=dict(np.load(C/'features.npz'))
    mapping=data['group']
    old=np.load(K/'common.npz')
    n=len(data['groups'])
    legacy=pd.Index(data['drugs']).get_indexer(old['drugs'])
    assert legacy.min()>=0
    r=[dict(np.load(K/f'rows{j}.npz')) for j in range(2)]
    for t in r:
        assert np.array_equal(mapping[legacy[t['drug']]],t['group'])
    gates=[]
    for f in range(5):
        heldcell=np.zeros(len(data['cells']),bool)
        heldgroup=np.zeros(n,bool)
        heldpair=np.zeros((len(data['cells']),n),bool)
        with np.load(K/f'f{f}.npz') as z:
            for j,t in enumerate(r):
                c,g=t['cell'],t['group']
                heldcell[c[np.r_[z[f'{j}_unseen_cell'],z[f'{j}_both_unseen']]]]=True
                heldgroup[g[np.r_[z[f'{j}_unseen_drug'],z[f'{j}_both_unseen']]]]=True
                i=np.r_[z[f'{j}_val'],z[f'{j}_unseen_pair']]
                heldpair[c[i],g[i]]=True
        gates.append(heldpair|heldcell[:,None]|heldgroup[None,:])
        for j,t in enumerate(r):
            with np.load(K/f'f{f}.npz') as z:
                assert np.array_equal(np.flatnonzero(~gates[-1][t['cell'],t['group']]),z[f'{j}_train'])
    cells=set(range(len(old['mids'])))
    drugs=set(legacy)
    counts=[];digests={}
    for k in NAMES:
        p=C/(k+'.npz')
        digests[k]=sha256_file(p)
        a=np.load(p)
        c,d=a['c'],a['d']
        cells.update(np.unique(c));drugs.update(np.unique(d))
        g=mapping[d]
        assert (data['groups'][np.unique(g)]!='EXCLUDE').all()
        bits=np.zeros(len(c),'uint8')
        for f in range(6):
            allowed=~gates[f][c,g] if f<5 else np.ones(len(c),bool)
            bits+=allowed.astype('uint8')<<f
            counts.append([k,f,int(allowed.sum()),len(c)-int(allowed.sum())])
        np.save(C/(k+'_bits.npy'),bits)
    pd.DataFrame(counts,columns=['source','fold','used','held']).to_csv(OUT/'splits.csv',index=False)
    info=dict(cells=len(cells),structures=len(drugs),groups=len(np.unique(mapping[list(drugs)])),
              extra=sum(x[2] for x in counts if x[1]==5),original=1004934)
    print(info)
    (OUT/'scale.json').write_text(json.dumps(info,indent=2))
    for p in [C/'features.npz',C/'chem.npy',*C.glob('*_bits.npy'),C/'ctrp_unique.npy']:
        digests[p.name]=sha256_file(p)
    (OUT/'input_hashes.json').write_text(json.dumps(digests,indent=2))
if __name__=='__main__':
    correct()
    run()
