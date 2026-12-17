"""Independent comparisons with frozen holdouts and cross-assay coverage in extra pools."""
import numpy as np
import pandas as pd
import json
from bulk_split import C,K,OUT,NAMES
from src.kconfig import QUADRANTS
from src.kdata import sha256_file

def coverage(left,right):
    # Distinct assays are never pooled into a single interpolation grid.
    def key(t):
        return t['c'].astype('int64')*100000+t['d']
    l,r=key(left),key(right)
    a=pd.DataFrame({'key':r,'dose':right['dose']}).groupby('key').dose.agg(['min','max']).reindex(l)
    ok=(a['min'].to_numpy()<=left['dose'])&(left['dose']<=a['max'].to_numpy())
    return ok

def audit():
    x=dict(np.load(C/'features.npz'))
    old=dict(np.load(K/'common.npz'))
    ik=pd.Index(x['drugs']).get_indexer(old['drugs'])
    assert (ik>=0).all() and len(x['drugs'])<100000
    assert np.array_equal(x['cells'][:len(old['mids'])],old['mids'])
    assert np.array_equal(x['genes'],old['genes'])
    a,b=[dict(np.load(K/f'rows{i}.npz')) for i in (0,1)]
    e=dict(c=a['cell'],d=ik[a['drug']],dose=a['dose'])
    t=dict(c=b['cell'],d=ik[b['drug']],dose=b['dose'])
    assert np.array_equal(x['group'][e['d']],a['group'])
    assert np.array_equal(x['group'][t['d']],b['group'])
    hold=[]
    for f in range(5):
        with np.load(K/f'f{f}.npz') as z:
            deny=[]
            for j,table in enumerate([a,b]):
                ix=np.concatenate([z[f'{j}_{k}'] for k in ('val',*QUADRANTS)])
                deny.append(table['cell'][ix]*100000+table['group'][ix])
            cell=np.unique(np.concatenate([tab['cell'][z[f'{j}_{q}']] for j,tab in enumerate([a,b]) for q in ('unseen_cell','both_unseen')]))
            group=np.unique(np.concatenate([tab['group'][z[f'{j}_{q}']] for j,tab in enumerate([a,b]) for q in ('unseen_drug','both_unseen')]))
            hold.append((cell,group,np.unique(np.concatenate(deny))))
    group_lookup=x['group']
    measured=np.load(K/'paired.npz')['expr']
    np.testing.assert_allclose(measured,np.load(C/'hms24.npz')['y'],atol=2e-6)
    support=np.zeros(len(e['c']),bool)
    for j in range(3):
        support|=coverage(e,{k:v[b['assay']==j] for k,v in t.items()})
    assert support.sum()==34861
    print('old support',support.sum())
    union=support.copy()
    record=[];hits=[]
    sec_old=set(ik[b['drug'][b['assay']==1]])
    hashes=json.loads((OUT/'input_hashes.json').read_text())
    train=pd.read_csv(OUT/'splits.csv').set_index(['source','fold'])
    for name in NAMES:
        assert sha256_file(C/(name+'.npz'))==hashes[name]
        p=dict(np.load(C/(name+'.npz')))
        c,d=p['c'],p['d']
        assert np.isfinite(p['y']).all() and (p['dose']>0).all()
        if name in ('ctrp_extra','secondary_extra'):assert (c>=len(old['mids'])).all()
        if name=='secondary_new_drugs':assert not sec_old.intersection(np.unique(d))
        g=group_lookup[d]
        bits=np.load(C/(name+'_bits.npy'))
        assert (bits&32).all()
        for f,(hc,hg,hp) in enumerate(hold):
            i=np.flatnonzero(bits & (1<<f))
            count=train.loc[(name,f),'used']
            assert len(i)==count
            assert not np.isin(c[i],hc).any() and not np.isin(g[i],hg).any()
            assert not np.isin(c[i].astype('int64')*100000+g[i],hp).any()
            record.append([name,f,len(i),0])
        if name in ('ctrp_extra','secondary_extra','secondary_new_drugs','primary19','primary24','hafner'):
            if name in ('hafner','primary19','primary24'):
                # Primary and GR are point observations, do not connect across replicates.
                def keys(z):
                    return pd.MultiIndex.from_arrays([z[k] for k in ('c','d','dose')])
                s=keys(e).isin(keys(p))
            else:s=coverage(e,p)
            hits.append([name,int(s.sum()),int((s&~support).sum()),int((s&~union).sum())])
            union|=s
        print(name,len(c),'ok',flush=True)
    pd.DataFrame(record,columns=['source','fold','train_rows','holdout_hits']).to_csv(OUT/'audit.csv',index=False)
    pd.DataFrame(hits,columns=['source','supported_e24','beyond_K4','increment_in_order']).to_csv(OUT/'potential_pairs.csv',index=False)
    print('potential',union.sum())
if __name__=='__main__':audit()
