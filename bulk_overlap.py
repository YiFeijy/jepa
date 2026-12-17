"""Measure exact-cell, exact-structure interpolation support outside the original expression set."""
from bulk_split import K,C,OUT
from bulk_audit import coverage
import pandas as pd
import numpy as np

def run():
    feat=np.load(C/'features.npz')
    old=np.load(K/'common.npz')
    mapping=pd.Index(feat['drugs']).get_indexer(old['drugs'])
    assert mapping.min()>=0
    a=dict(np.load(C/'extra_expression.npz'))
    e=dict(np.load(K/'rows0.npz'))
    t=dict(np.load(K/'rows1.npz'))
    orig={'c':e['cell'],'d':mapping[e['drug']],'dose':e['dose']}
    new={k:a[k][a['t']==24] for k in orig}
    controls=pd.read_parquet(C/'candidate_expression.parquet')
    assert np.array_equal(controls.sig_id.to_numpy(),a['ids'])
    flags=[]
    for name,table in [('original',orig),('extra',new)]:
        support=np.zeros(len(table['c']),bool)
        def record(tag,z):
            m=coverage(table,z)
            flags.append([name,len(m),tag,int(m.sum()),int((m&~support).sum()),int((support|m).sum())])
            support[:]|=m
        for j,src in enumerate(['CTRP','PRISM','HMS']):
            i=t['assay']==j
            record(src,dict(c=t['cell'][i],d=mapping[t['drug'][i]],dose=t['dose'][i]))
        for src in ['secondary_new_drugs','secondary_extra','ctrp_extra']:
            with np.load(C/f'{src}.npz') as z:record(src,z)
        if name=='original':assert support.sum()==38409
    counts=pd.DataFrame(flags,columns=['expression24','n','source','covered','added','cumulative'])
    print(counts.to_string(index=False))
    counts.to_csv(OUT/'expression_support.csv',index=False)
    full=np.concatenate([orig['c'],new['c']])
    print('E24',len(full),len(set(full)),len(set(orig['d']).union(new['d'])))
    ss=[]
    for tag,sch in [('original',orig),('extra',new)]:
        for k,v in zip(*np.unique(sch['c'],return_counts=True)):
            ss.append([tag,feat['cells'][k],v])
    pd.DataFrame(ss,columns=['pool','ModelID','n']).to_csv(OUT/'expression_cells.csv',index=False)
if __name__=='__main__':run()
