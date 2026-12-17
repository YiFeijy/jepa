"""Independent full-row checks of K4 split and geometry, plus negative tests of the mask."""
import json
import numpy as np
import torch
from kprepare import C,OUT,ROOT,version
from src.kconfig import QUADRANTS,GRID_TO_FUNC_DIMS
from kfusion import Teacher,masked_mse

def checks():
    manifest=json.loads((C/'ready.json').read_text())
    assert manifest['version']==version()
    rows=[dict(np.load(C/f'rows{j}.npz')) for j in range(2)]
    e,t=rows
    y=np.load(C/'y1.npy')
    np.testing.assert_array_equal(t['mask'],np.array([[1,0,0,0],[0,1,0,0],[0,0,1,1]])[t['assay']])
    pair=dict(np.load(C/'paired.npz'))
    assert np.array_equal(pair['idx'],np.where(t['assay']==2)[0])
    parts=['train','val',*QUADRANTS]
    audit=[]
    for f in range(6):
        z=dict(np.load(C/f'f{f}.npz'))
        allow=[]
        disjoint=set()
        for part in parts if f<5 else ['train']:
            keys=set()
            for j,r in enumerate(rows):
                i=z[f'{j}_{part}']
                keys.update(np.unique(r['cell'][i]*100000+r['group'][i]).tolist())
            assert not disjoint.intersection(keys)
            disjoint.update(keys)
        for j,r in enumerate(rows):
            n=len(r['row'])
            train=z[f'{j}_train']
            tr=np.zeros(n,bool)
            tr[train]=True
            allow.append(tr)
            assert np.array_equal(np.sort(np.concatenate([z[f'{j}_{p}'] for p in (parts if f<5 else ['train'])])),np.arange(n))
            if f<5:
                with np.load(ROOT/'cache'/f'f{f}.npz') as old:
                    for part in parts:
                        i=z[f'{j}_{part}']
                        assert np.array_equal(old[f'{j}_{part}'],i if j==0 else i[r['assay'][i]==0])
            meta=z[f'{j}_meta']
            if f<5:
                assert not meta[z[f'{j}_both_unseen']][:,[1,7,10]].any()
                assert not meta[z[f'{j}_unseen_cell'],10].any()
                assert not meta[z[f'{j}_unseen_drug']][:,[1,7]].any()
            for b,col in enumerate((1,7,10)):
                v=np.load(C/f'f{f}_{j}_{b}.npy',mmap_mode='r')
                for a in range(0,n,16384):
                    s=slice(a,a+16384)
                    assert not v[s][meta[s,col]==0].any()
                    if j:assert not v[s][r['mask'][s]==0].any()
        ht=z['hms_rows']
        assert np.array_equal(ht,np.flatnonzero(allow[1]&(t['assay']==2)))
        assert np.array_equal(z['hms_expr'],pair['expr'][ht-pair['idx'][0]])
        for d in range(4):
            v=y[allow[1] & t['mask'][:,d].astype(bool),d].astype('d')
            np.testing.assert_allclose([v.mean(),v.std()],[z['1_mu'][d],z['1_sd'][d]],rtol=1e-5)
        def check(i,j,query,knots,pos,own=False):
            a,b=rows[i],rows[j]
            l,h=knots.T
            assert allow[i][query].all() and allow[j][knots].all()
            for k in ['cell','drug','group']:
                assert (a[k][query,None]==b[k][knots]).all()
            assert (b['assay'][l]==b['assay'][h]).all()
            if own:assert (a['assay'][query]==b['assay'][l]).all()
            d,lo,hi=a['dose'][query],b['dose'][l],b['dose'][h]
            assert ((lo<=d)&(d<=hi)).all()
            if own:assert ((lo<d)&(d<hi)).all()
            np.testing.assert_allclose(np.log10(d),np.log10(lo)+pos[:,0]*pos[:,1],atol=2e-6)
        for name,i,j,p in [('frev',1,0,'frp'),('eown',0,0,'eop'),('fown',1,1,'fop')]:
            v=z[name]
            check(i,j,v[:,0],v[:,1:],z[p],i==j)
        assert z['available'].any(1).all()
        for a in range(3):
            valid=z['available'][:,a].astype(bool)
            ix=z['knots'][valid,a]
            assert (t['assay'][ix]==a).all()
            check(0,1,z['eq'][valid],ix,z['pos'][valid,a])
        audit.append(dict(fold=f,hms_pairs=len(ht),passed=True))
        print('PASS',f,flush=True)
    return audit

def negative_tests():
    torch.manual_seed(42)
    teacher=Teacher().eval()
    mask=torch.tensor([[1.,0.,0.,0.],[0.,0.,1.,1.]])
    y=torch.randn_like(mask)
    poison=torch.where(mask.bool(),y,float('nan'))
    ix=torch.arange(2)
    enc=lambda v:teacher.encode(1,dict(y=v,mask=mask),ix)
    torch.testing.assert_close(enc(y),enc(poison))
    p=torch.randn_like(y,requires_grad=True)
    loss=masked_mse(p,poison,mask)
    loss.backward()
    assert torch.isfinite(loss) and not p.grad[mask==0].any()
    grids=torch.randn(2,3,32)
    m=torch.tensor([[1,0,0],[1,1,0.]])
    pos=torch.rand(2,3,3)
    torch.testing.assert_close(teacher.combine(grids,pos,m),
                               teacher.combine(grids+999*(1-m[...,None]),pos,m))
    print('PASS missing-label, gradient and missing-grid checks')

if __name__=='__main__':
    negative_tests()
    result=checks()
    (OUT/'audit.json').write_text(json.dumps(result,indent=2))
