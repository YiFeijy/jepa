"""Readable full-fit training examples and cell roster for auditing input vs label."""
from bulk_split import K,C,RAW,OUT,NAMES
import pandas as pd
import numpy as np
import json

def run():
    x=np.load(C/'features.npz')
    cells=x['cells']
    roster=pd.read_csv(RAW/'CCLE_DepMap_24Q4/Model.csv',usecols=['ModelID','CellLineName','RRID','OncotreeLineage']).set_index('ModelID').reindex(cells)
    roster.index.name='ModelID'
    old=np.load(K/'common.npz')
    zcols=[]
    def add(name,c):
        roster[name]=np.bincount(c,minlength=len(cells))
        zcols.append(name)
    for j in (0,1):
        with np.load(K/f'rows{j}.npz') as r:
            if j:
                for t,name in enumerate(['ctrp','prism','hms']):add(name,r['cell'][r['assay']==t])
            else:add('lincs24',r['cell'])
    for name in NAMES:
        if name!='hms24':
            with np.load(C/f'{name}.npz') as z:add(name,z['c'])
    a=dict(np.load(C/'extra_expression.npz'))
    for t in np.unique(a['t']):add('extra_'+str(t)+'h',a['c'][a['t']==t])
    roster['total']=roster[zcols].sum(axis=1)
    roster['original_84']=roster.index.isin(old['mids'])
    r=roster[roster.total>0]
    assert len(r)==1160 and r.total.sum()==13505866
    r.to_csv(OUT/'cells.csv')
    u=dict(np.load(C/'joint_f5.npz'))
    q=u['q']
    idx=np.flatnonzero((a['c'][q]>=84)&(u['active'][:,1]>0)&(u['pos'][:,1,1]>0))
    table=dict(np.load(C/'secondary_extra.npz'))
    examples=[]
    for k in idx:
        row=q[k]
        c,d,dose=[a[v][row] for v in ('c','d','dose')]
        js=np.flatnonzero((table['c']==c)&(table['d']==d))
        if not len(js):continue
        lo=js[table['dose'][js]<=dose][-1]
        hi=js[table['dose'][js]>=dose][0]
        assert lo!=hi
        np.testing.assert_allclose(u['y'][k,1,:,1],table['y'][[lo,hi],0])
        assert u['mask'][k,1,0].tolist()==[0,1,0,0]
        alpha=np.log(float(dose)/table['dose'][lo].item())/np.log(table['dose'][hi].item()/table['dose'][lo].item())
        np.testing.assert_allclose(alpha,u['pos'][k,1,0],atol=1e-6)
        examples.append(dict(extra_row=int(row),joint_row=int(k),sig_id=str(a['ids'][row]),
             input=dict(ModelID=str(cells[c]),name=str(r.loc[cells[c],'CellLineName']),inchikey=str(x['drugs'][d]),
                        dose_uM=float(dose),gene_ids=x['genes'][:5].tolist(),ccle_first5=x['cc'][c,:5].tolist(),
                        structure_vector_row=int(d)),
             label=dict(expression24_first5=a['y'][row,:5].tolist()),
             teacher=dict(pool='secondary_extra',rows=[int(lo),int(hi)],dose_uM=table['dose'][[lo,hi]].tolist(),
                          lfc=table['y'][[lo,hi],0].tolist(),log_fraction=float(alpha))))
        if len(examples)==4:break
    assert len(examples)==4
    (OUT/'examples.json').write_text(json.dumps(examples,indent=2))
    print(examples[0])
if __name__=='__main__':run()
