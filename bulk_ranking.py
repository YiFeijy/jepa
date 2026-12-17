"""Check cross-cell ranking within drug and dose separately from aggregate errors."""
from bulk_report import ARMS,OUT,folder,k,QUADRANTS,PATHS,KFUNC_NAMES
import numpy as np
import pandas as pd


def by_group(x):
    # One observation per cell per dose bin. Count each eligible bin once.
    v=x.groupby(['drug','dose','cell'],sort=True).mean().reset_index(level='cell',drop=True)
    g=v.groupby(level=[0,1])
    std=g['truth'].std(ddof=0)
    ok=(g.size()>=5)&(std>1.e-6)&(g.truth.max()-g.truth.min()>1.e-6)
    ranks=g.rank(method='average')
    z=ranks-ranks.groupby(level=[0,1]).transform('mean')
    square=z.pow(2).groupby(level=[0,1]).sum()
    dot=z.mul(z.truth,axis=0).groupby(level=[0,1]).sum()
    denom=square.mul(square.truth,axis=0).pow(.5)
    rho=(dot/denom).fillna(0).loc[ok]
    rho.loc[:, :]=rho.mask(g.std(ddof=0).loc[ok].le(1.e-6),0)
    assert np.allclose(rho.truth,1)
    return rho.drop(columns='truth')

def ranking(arms):
    rows=[]
    r=dict(np.load(k.C/'rows1.npz'))
    y=np.load(k.C/'y1.npy')
    for f in range(5):
        with np.load(k.C/f'f{f}.npz') as z:
            files={a:dict(np.load(folder(a,f)/'test1.npz')) for a in arms}
            pos=0
            for q in QUADRANTS:
                ix=z['1_'+q]
                for dim in [0,1]:
                    loc=np.flatnonzero(r['mask'][ix,dim])
                    i=ix[loc]
                    x=pd.DataFrame(dict(drug=r['drug'][i],cell=r['cell'][i],dose=np.round(r['ld'][i].astype(float),2),truth=y[i,dim]))
                    for arm,tab in files.items():
                        assert np.array_equal(tab['index'][pos+loc],i)
                        for p in PATHS:x[arm+'_'+p]=tab[p][pos+loc,dim]
                    ranks=by_group(x)
                    for col,v in ranks.mean().items():
                        a,p=col.split('_')
                        rows.append([f,q,KFUNC_NAMES[dim],a,p,len(ranks),v])
                pos+=len(ix)
    z=pd.DataFrame(rows,columns=['fold','quadrant','endpoint','arm','path','n_groups','mean_rho'])
    summary=z.groupby(['quadrant','endpoint','arm','path']).agg(mean_rho=('mean_rho','mean'),folds=('mean_rho','count'),groups=('n_groups','sum')).reset_index()
    print(summary.query('path=="pure"').pivot(index=['quadrant','endpoint'],columns='arm',values='mean_rho').round(4).to_string())
    if list(arms)==list(ARMS):
        z.to_csv(OUT/'ranking_folds.csv',index=False)
        summary.to_csv(OUT/'ranking.csv',index=False)
if __name__=='__main__':ranking(ARMS)
