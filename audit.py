"""Validate participation, dose geometry and train-only coverage separately from optimizer."""
from prepare import OUT,C,OLD,QUADRANTS
import pandas as pd
import numpy as np
import json

rows=[dict(np.load(C/f'rows{j}.npz')) for j in range(2)]
common=np.load(C/'common.npz')
mids,drugs=common['mids'],common['drugs']
availability=[]
example=[]
for f in range(6):
    z=dict(np.load(C/f'f{f}.npz'))
    allowed=[]
    used={}
    for j,t in enumerate(rows):
        idx=z[f'{j}_train']
        train=np.zeros(len(t['row']),dtype=bool);train[idx]=True
        allowed.append(train)
        parts=['train']+(['val',*QUADRANTS] if f<5 else [])
        assert np.array_equal(np.sort(np.concatenate([z[f'{j}_{tag}'] for tag in parts])),np.arange(len(train)))
        for tag in parts:
            i=z[f'{j}_{tag}']
            key=100000*t['cell'][i]+t['group'][i]
            used.setdefault(tag,set()).update(np.unique(key).tolist())
        meta=z[f'{j}_meta']
        assert np.isfinite(meta).all()
        if f<5:
            q=np.load(OLD/f'splits/fold{f}.npz')
            for tag in parts:assert np.array_equal(z[f'{j}_{tag}'],q[['e24','ctrp'][j]+'_'+tag])
            for tag in ['both_unseen','unseen_cell']:
                assert not meta[z[f'{j}_{tag}'],10].any()
            for tag in ['both_unseen','unseen_drug']:
                assert not meta[z[f'{j}_{tag}']][:,[1,7]].any()
        assert np.all(z[f'{j}_weight']>0)
        for k,col in enumerate([1,7,10]):
            bank=np.load(C/f'f{f}_{j}_{k}.npy',mmap_mode='r')
            assert bank.shape==(len(train),[978,1][j])
            for i in range(0,len(train),8192):
                assert not bank[i:i+8192][meta[i:i+8192,col]==0].any()
    assert len(set.union(*used.values()))==sum(map(len,used.values()))
    for j,t in enumerate(rows):
        for k,r in enumerate(rows):
            a,l,h=z[f'links{j}{k}'].T
            assert allowed[j][a].all() and allowed[k][l].all() and allowed[k][h].all()
            for feat in ['cell','drug','group']:
                assert np.array_equal(t[feat][a],r[feat][l]) and np.array_equal(t[feat][a],r[feat][h])
            d,lo,hi=t['dose'][a],r['dose'][l],r['dose'][h]
            assert ((lo<=d)&(d<=hi)).all()
            if j==k:assert ((lo<d)&(d<hi)).all()
            u=z[f'pos{j}{k}'][:,0]
            assert (u>=0).all() and (u<=1).all()
            np.testing.assert_allclose(np.log10(d.astype(float)),(1-u)*np.log10(lo.astype(float))+u*np.log10(hi.astype(float)),atol=2e-6)
            availability.append(dict(fold=f,query=['expression','ATP'][j],curve=['expression','ATP'][k],
                train=int(allowed[j].sum()),supported=len(a),exact=int((lo==hi).sum()),within_2p2=int((hi/lo<=2.2).sum()),
                cells=len(np.unique(t['cell'][a])),drugs=len(np.unique(t['drug'][a])),groups=len(np.unique(t['group'][a])),
                combinations=len(np.unique(t['cell'][a]*100000+t['drug'][a])),median_gap=float(np.median(hi/lo))))
            if j!=k:
                for u0 in np.flatnonzero(lo<hi)[:3]:
                    example.append([f,j,k,t['row'][a[u0]],r['row'][l[u0]],r['row'][h[u0]],mids[t['cell'][a[u0]]],
                                    drugs[t['drug'][a[u0]]],lo[u0],d[u0],hi[u0],u[u0]])
    print('PASS',f,flush=True)
pd.DataFrame(availability).to_csv(OUT/'support.csv',index=False)
pd.DataFrame(example,columns=['fold','query_task','curve_task','query_source_row','low_source_row','high_source_row','ModelID','inchikey','lo_uM','dose_uM','hi_uM','frac']).to_csv(OUT/'examples.csv',index=False)
