"""Recheck all assignments against the K4 splits and count active entities, not catalog entries."""
from bulk_split import NAMES,C,K,OUT,QUADRANTS
from src.kdata import sha256_file
import json
import numpy as np
import pandas as pd

def run():
    x=np.load(C/'features.npz')
    old=np.load(K/'common.npz')
    p=C/'extra_expression.npz'
    assert sha256_file(p)==(OUT/'extra_expression.sha256').read_text().strip()
    a=dict(np.load(p))
    extra=pd.read_parquet(C/'candidate_expression.parquet')
    assert np.array_equal(a['ids'],extra.sig_id)
    assert np.array_equal(x['cells'][a['c']],extra.ModelID)
    assert np.array_equal(x['drugs'][a['d']],extra.inchikey)
    assert np.array_equal(a['t'],extra.pert_time)
    assert (~np.isin(x['groups'][x['group'][a['d']]],['EXCLUDE'])).all()
    c=a['c']
    g=x['group'][a['d']]
    rows=[dict(np.load(K/f'rows{j}.npz')) for j in (0,1)]
    i0=pd.Index(x['drugs']).get_indexer(old['drugs'])
    cells=set()
    drugs=set()
    for r in rows:
        cells.update(np.unique(r['cell']))
        drugs.update(i0[np.unique(r['drug'])])
    start=sum(len(r['cell']) for r in rows)
    def scale(n):
        return dict(rows=n,cells=len(cells),structures=len(drugs),groups=len(np.unique(x['group'][list(drugs)])))
    stats={'k4':scale(start)}
    n=start
    for name in NAMES:
        with np.load(C/f'{name}.npz') as z:
            cells.update(np.unique(z['c']))
            drugs.update(np.unique(z['d']))
            if name!='hms24':n+=len(z['c'])
    stats['bulk']=stats['pairs']=scale(n)
    cells.update(c)
    drugs.update(a['d'])
    stats['joint']=stats['all']=scale(n+len(c))
    print(stats,flush=True)
    records=[]
    for f in range(6):
        with np.load(K/f'f{f}.npz') as z:
            ix=np.flatnonzero(a['bits']&(1<<f))
            if f==5:assert len(ix)==len(c)
            for j,r in enumerate(rows if f<5 else []):
                for q in ('val',*QUADRANTS):
                    b=z[f'{j}_{q}']
                    if q in ['both_unseen','unseen_cell']:assert not np.intersect1d(c[ix],r['cell'][b]).size
                    if q in ['both_unseen','unseen_drug']:assert not np.intersect1d(g[ix],r['group'][b]).size
                    assert not np.intersect1d(c[ix]*100000+g[ix],r['cell'][b]*100000+r['group'][b]).size
            records.append([f,len(ix),0])
        with np.load(C/f'paired_f{f}.npz') as pairs,np.load(C/'secondary_new_drugs.npz') as sec:
            j=pairs['source_index']
            assert (np.load(C/'secondary_new_drugs_bits.npy')[j]&(1<<f)).all()
            assert np.array_equal(pairs['c'],sec['c'][j])
            assert np.array_equal(i0[pairs['d']],sec['d'][j])
            assert np.array_equal(pairs['y'],sec['y'][j,0])
    (OUT/'active.json').write_text(json.dumps(stats,indent=2))
    pd.DataFrame(records,columns=['fold','train_rows','holdout_hits']).to_csv(OUT/'extra_audit.csv',index=False)
if __name__=='__main__':run()
