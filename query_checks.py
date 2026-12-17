"""CPU regression tests for the observation boundary and archived metrics."""
from types import SimpleNamespace
import json
import numpy as np
import pandas as pd
import torch
from query_model import Teacher,error
from query_bank import K,OUT
from src.kmetrics import evaluate_scalar_endpoint
from bulk_ranking import by_group

def check_coverage():
    from query_sweep import SIZE, fingerprint
    runs=pd.read_csv(OUT/'runs.csv')
    assert len(runs)==30 and runs.groupby('arm').fold.nunique().eq(6).all()
    sweep=runs[runs.arm=='sweep'].set_index('fold')
    assert sweep.sweep_signature.eq(fingerprint()).all()
    visits=pd.read_csv(OUT/'sweep_neighbors.csv').set_index(['fold','target'],verify_integrity=True)
    logs=pd.read_csv(OUT/'sweep_coverage.csv').set_index(['fold','target'],verify_integrity=True)
    sampled=pd.read_csv(OUT/'sampling.csv').set_index(['fold','target','stage'],verify_integrity=True)
    assert len(visits)==len(logs)==12 and len(sampled)==36
    for f in range(6):
        for j,target in enumerate(('expression','function')):
            v=visits.loc[f,target]
            q=logs.loc[f,j]
            sizes=sweep.loc[f,['n_e','n_f']].to_list()
            source,peer=sizes[j],sizes[1-j]
            assert q.queries==v.queries==source and v.donor_pool==peer
            assert q.steps*SIZE[j]-q.padding==source and 0<=q.padding<SIZE[j]
            assert v.with_neighbor==q.with_neighbor and v.blocked_pair_hits==0
            assert 0<=v.neither<=v.with_neighbor<=source
            assert v.with_neighbor-v.neither<=v.same_structure+v.same_cell
            assert 0<=v.extra_donors<=v.unique_donors<=peer
            for phase in ('soft','teacher','distill'):
                r=sampled.loc[f,target,phase]
                assert 0<=r.queries_without_anchor<=r.unique_queries<=min(source,r.draws)
                assert 0<=r.extra_donors<=r.unique_donors<=r.donor_pool==peer

def check():
    check_coverage()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    teacher=Teacher().eval()
    assert error(torch.ones(2,978),torch.zeros(2,978),torch.ones(2,1)).eq(1).all()
    mask=torch.tensor([[1.,0,0,0],[0,1,0,0]])
    obs=torch.randn(2,4,requires_grad=True)
    z=teacher.obs(1,obs,mask)
    z.sum().backward()
    assert obs.grad[~mask.bool()].eq(0).all()
    p=torch.tensor([[0.,1.,0.],[1.,1.,0.]])
    y=torch.randn(2,2,978)
    v=teacher.interpolate(0,y,None,p)
    torch.testing.assert_close(v.flatten(1),teacher.obs(0,y[[0,1],[0,1]],None)[:,:64])
    # Deliberately remove every candidate. Predictions and gates must both be exactly zero.
    i=torch.arange(16).expand(2,16)
    b=SimpleNamespace(c=torch.zeros(16,dtype=torch.long),d=torch.zeros(16,dtype=torch.long),
                      ld=torch.zeros(16),y=torch.randn(16,978),candidates=lambda *args:(i,torch.zeros_like(i,dtype=torch.bool)))
    x=SimpleNamespace(cm=torch.randn(1,64),dm=torch.randn(1,128),bank=[b])
    code,conf=teacher.retrieve(0,x,torch.zeros(2,dtype=torch.long),torch.zeros(2,dtype=torch.long),torch.zeros(2),torch.randn(2,160),None)
    assert torch.count_nonzero(code)==0 and torch.count_nonzero(conf)==0
    from query_train import run_dir
    r=dict(np.load(K/'rows1.npz'))
    archive=dict(np.load(run_dir(0,'soft')/'test1.npz'))
    q=np.load(K/'f0.npz')['1_unseen_pair']
    truth=np.load(K/'y1.npy')
    for dim in (0,1):
        k=np.flatnonzero(r['mask'][q,dim])
        i=q[k]
        a=truth[i,dim];v=archive['pure'][k,dim]
        c,d,ld=r['cell'][i],r['drug'][i],r['ld'][i].astype(float)
        stats=evaluate_scalar_endpoint(a,v,c,d,ld)[0]
        tab=pd.DataFrame(dict(cell=c,drug=d,dose=ld.round(2),truth=a,pred=v))
        assert abs(by_group(tab).pred.mean()-stats['ctrp_cell_spearman'])<1.e-7
    for arm in ('warm','sweep'):
        pd.testing.assert_frame_equal(pd.read_csv(OUT/'hidden_counts.csv'),pd.read_csv(OUT/f'{arm}_hidden_counts.csv'))
    a=pd.read_csv(OUT/'scores.csv')
    assert a.groupby(['fold','metric','quadrant']).n.nunique().max()==1
    # Archive a compact description of sample identity without copying any raw responses.
    counts=[]
    sides=[]
    for j in [0,1]:
        r=np.load(K/f'rows{j}.npz')
        tab=pd.DataFrame({k:r[k] for k in ('cell','drug','dose')})
        tab['row'+str(j)]=np.arange(len(tab))
        sides.append(tab)
    exact=sides[0].merge(sides[1])
    seen=np.zeros(len(exact),int)
    for f in range(5):
        z=np.load(K/f'f{f}.npz')
        s=[]
        for j in (0,1):
            test=np.concatenate([z[f'{j}_{k}'] for k in ('unseen_pair','unseen_cell','unseen_drug','both_unseen')])
            s.append(exact['row'+str(j)].isin(test).to_numpy())
        assert np.array_equal(*s)
        seen+=s[0]
    count=dict(unique_expression=int(exact.row0.nunique()),unique_links=len(seen),test_links=int(seen.sum()),test_unique=int((seen>0).sum()))
    assert seen.sum()==pd.read_csv(OUT/'hidden_counts.csv').links.sum()
    print(count)
    (OUT/'checked.json').write_text(json.dumps(count,indent=2))
if __name__=='__main__':check()
