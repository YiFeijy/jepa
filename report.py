"""Compare exact frozen test rows to reference endpoints with paired group resampling."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import pickle,json
import numpy as np
import pandas as pd
from prepare import OUT,C,OLD,QUADRANTS
from src.config import SEEDS
from src.metrics import evaluate_ctrp
from concurrent.futures import ProcessPoolExecutor

def metrics_v(job):
    f,s,arm=job
    root=OUT/f'{arm}_f{f}_s{s}'
    z=dict(np.load(root/'test1.npz'))
    r=dict(np.load(C/'rows1.npz'))
    y=np.load(C/'y1.npy').ravel()
    records=[]
    with np.load(C/f'f{f}.npz') as fold:
        a=0
        for q in QUADRANTS:
            ix=fold['1_'+q]
            part=slice(a,a+len(ix))
            assert np.array_equal(z['index'][part],ix)
            for path in ('pure','prior'):
                p=z[path+'_pred'][part]
                np.testing.assert_allclose(z[path][part],abs(p-y[ix]),atol=5e-7)
                res,_=evaluate_ctrp(y[ix],p,r['cell'][ix],r['drug'][ix],r['ld'][ix])
                records.append(dict(fold=f,seed=s,arm=arm,path=path,quadrant=q,**res))
            a+=len(ix)
    return records

def report(controls=True):
    records=[];gates=[];diffs=[]
    jobs=[(s,a) for s in SEEDS for a in ('fusion','masked')]
    if controls: jobs+=[(42,'fixed'),(42,'no_jepa')]
    rows=[dict(np.load(C/f'rows{j}.npz')) for j in (0,1)]
    groups=np.load(C/'common.npz')['groups']
    y=np.load(C/'y1.npy').ravel()
    with ProcessPoolExecutor(6) as pool:
        pending=[pool.submit(metrics_v,(f,s,arm)) for f in range(5) for s,arm in jobs]
        for f in range(5):
            with open(OLD/f'step3_full_runs/fold_cache/fold{f}_bundle.pkl','rb') as handle:
                ref=pickle.load(handle)
            with np.load(C/f'f{f}.npz') as fold:
                for j,tag in enumerate(['e24','ctrp']):
                    ids=np.concatenate([fold[f'{j}_{q}'] for q in QUADRANTS])
                    scores={}
                    for s,arm in jobs:
                        root=OUT/f'{arm}_f{f}_s{s}'
                        info=json.loads((root/'done.json').read_text())
                        z=dict(np.load(root/f'test{j}.npz'))
                        assert np.array_equal(z['index'],ids)
                        assert np.allclose(z['weights'].sum(1),1,atol=1e-6)
                        scores[arm,s]=z
                        pos=0
                        for q in QUADRANTS:
                            ix=fold[f'{j}_{q}']
                            sl=slice(pos,pos+len(ix));pos+=len(ix)
                            if q=='both_unseen':
                                assert np.array_equal(z['pure'][sl],z['prior'][sl])
                            w=z['weights'][sl].mean(0)
                            gates.append([f,s,arm,tag,q,*w])
                            if j==1:continue
                            for path in ['pure','prior']:
                                p=z[path][sl]
                                records.append(dict(fold=f,seed=s,arm=arm,path=path,quadrant=q,
                                    e24_pcc=p.mean(),e24_mse=z[path+'_mse'][sl].mean(),
                                    e24_hiq_pcc=p[rows[0]['hiq'][ix]==1].mean(),n_e24=len(ix),
                                    selected_e=info['epochs'][0],selected_v=info['epochs'][1]))
                    pos=0
                    for q in QUADRANTS:
                        ix=fold[f'{j}_{q}']
                        sl=slice(pos,pos+len(ix));pos+=len(ix)
                        g=rows[j]['group'][ix]
                        assert np.array_equal(groups[g],ref['groups'][tag,q])
                        if j:np.testing.assert_allclose(y[ix],ref['ctrp_true'][q])
                        metric=['e24_pcc','ctrp_mae'][j]
                        pure,hist=[np.mean([scores['fusion',s][p][sl] for s in SEEDS],axis=0) for p in ('pure','prior')]
                        mp,mh=[np.mean([scores['masked',s][p][sl] for s in SEEDS],axis=0) for p in ('pure','prior')]
                        comparisons={'masked_pure_minus_M1':mp-ref['scores'][metric,q,'M1_direct'],
                                     'masked_prior_minus_M4':mh-ref['scores'][metric,q,'M4_adaptive_res'],
                                     'masked_prior_minus_pure':mh-mp,'mask_gain_pure':mp-pure,'mask_gain_prior':mh-hist,
                                     'pure_minus_M1':pure-ref['scores'][metric,q,'M1_direct'],
                                     'prior_minus_M4':hist-ref['scores'][metric,q,'M4_adaptive_res'],
                                     'prior_minus_pure':hist-pure}
                        if controls:
                            for p in ['pure','prior']:
                                for arm in ['fixed','no_jepa']:
                                    comparisons[f'{p}_minus_{arm}_s42']=scores['masked',42][p][sl]-scores[arm,42][p][sl]
                        masks=[(metric,np.ones(len(ix),bool))]
                        if j:masks.append(('strong_mae',y[ix]<=.5))
                        for met,mask in masks:
                            # Equal fold weights at point estimate, cluster weights across folds.
                            b=pd.DataFrame({k:v[mask] for k,v in comparisons.items()})
                            b['n']=1.
                            b=b.groupby(g[mask]).sum()/mask.sum()
                            b['quadrant']=q;b['metric']=met
                            diffs.append(b.reset_index(names='group'))
        vr=pd.DataFrame([d for p in pending for d in p.result()])
    res=pd.DataFrame(records).merge(vr,on=['fold','seed','arm','path','quadrant'],validate='1:1')
    assert len(res)==5*len(jobs)*8
    res.to_csv(OUT/'scores.csv',index=False)
    pd.DataFrame(gates,columns=['fold','seed','arm','task','quadrant','condition','drug','cell','student']).to_csv(OUT/'gates.csv',index=False)
    cols=['e24_pcc','e24_mse','e24_hiq_pcc','ctrp_mae','ctrp_strong_mae','ctrp_cell_spearman','ctrp_drug_spearman']
    main=res[res.arm.isin(['fusion','masked'])].groupby(['arm','path','quadrant'])[cols].mean().reset_index()
    main['model']=main.pop('arm')+'_'+main.pop('path')
    main=main[['quadrant','model']+cols]
    base=pd.read_csv(OLD/'summary/main_5fold_3seed_summary.csv').query("panel=='full_natural' and model in ['M1_direct','M4_adaptive_res']")
    main=pd.concat([main,base[main.columns]]).sort_values(['quadrant','model'])
    main.to_csv(OUT/'summary.csv',index=False)
    print(main.round(6).to_string(index=False))
    res[res.seed==42].groupby(['path','quadrant','arm'])[cols].mean().to_csv(OUT/'controls.csv')
    out=[]
    for (q,metric),z in pd.concat(diffs).groupby(['quadrant','metric']):
        a=z.drop(columns=['quadrant','metric']).groupby('group').sum()
        n=a.pop('n').to_numpy()
        vals=a.to_numpy(dtype=float)
        point=vals.sum(0)/n.sum()
        rng=np.random.default_rng(20261217)
        sims=[]
        for _ in range(30):
            counts=rng.multinomial(len(n),np.full(len(n),1/len(n)),size=100)
            sims.append(counts@vals/(counts@n)[:,None])
        ci=np.quantile(np.concatenate(sims),[.025,.975],axis=0)
        for i,col in enumerate(a.columns):
            out.append([q,metric,col,len(n),point[i],*ci[:,i]])
    pd.DataFrame(out,columns=['quadrant','metric','contrast','groups','delta','low','high']).to_csv(OUT/'contrasts.csv',index=False)
if __name__=='__main__':
    import sys
    report('--main' not in sys.argv)
