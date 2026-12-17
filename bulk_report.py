"""Score five seed-matched models on the frozen K4 test rows, in native units."""
from kreport import contrast, safe_spearman, KFUNC_NAMES, QUADRANTS
import numpy as np
import pandas as pd
from collections import defaultdict
import json
import ktrain as k
import bulk_train as bulk
import bulk_pairs as pairs
import bulk_all as all_data
import bulk_joint as joint

OUT=bulk.OUT
ARMS={'k4':k,'bulk':bulk,'pairs':pairs,'all':all_data,'joint':joint}
PATHS=('pure','prior')

def folder(arm,f):
    return ARMS[arm].OUT/f'{arm}_f{f}_s42'

def read(path):
    return json.loads(path.read_text())

def verify():
    audit=pd.read_csv(OUT/'audit.csv')
    splits=pd.read_csv(OUT/'splits.csv').set_index(['fold','source'])
    assert len(audit)==65 and not audit.holdout_hits.any()
    inv=pd.read_csv(OUT/'source_inventory.csv').set_index('source')
    coverage=pd.read_csv(k.OUT/'coverage.csv').set_index('fold')
    runs=[]
    for arm,mod in ARMS.items():
        token=mod.signature()
        choices=[]
        for f in range(6):
            d=folder(arm,f)
            done=read(d/'done.json')
            assert done['signature']==token and done['fold']==f and done['seed']==42
            assert (done['steps']*np.array(k.B)>=coverage.loc[f,['expression','assay0','assay1','assay2']].values).all()
            hist=read(d/'history.json')
            assert np.isfinite([ep['loss'] for ep in hist]).all()
            if f<5:
                val=np.stack([ep['val'] for ep in hist])
                assert len(hist)==k.EPOCHS and np.isfinite(val).all()
                assert (val.mean(2).argmin(0)+1).tolist()==done['epochs']
                choices.append(done['epochs'])
            else:
                assert np.array_equal(np.median(choices,axis=0),done['epochs'])
                assert len(hist)==max(done['epochs']) and all(ep['val'] is None for ep in hist)
            if arm=='joint':
                q=pd.read_csv(OUT/'joint.csv').set_index('fold').loc[f]
                assert done['queries']==q.added and q.added<=joint.BATCH*done['steps']
            if arm in ('all','joint'):
                audit_extra=pd.read_csv(OUT/'extra_audit.csv').set_index('fold').loc[f]
                assert audit_extra.holdout_hits==0 and done['extra_rows']==audit_extra.train_rows
                assert done['extra_rows']<=done['steps']*done['extra_batch']
            if arm=='bulk':
                p=read(d/'pretrain.json')
                assert len(p['history'])==bulk.PASSES and np.isfinite([x['loss'] for x in p['history']]).all()
                assert p['sources']==list(bulk.NAMES)
                assert p['used']==[int(splits.loc[(f,n),'used']) for n in p['sources']]
                assert (p['steps']*np.array(p['batch'])>=p['used']).all()
                if f==5:assert p['used']==inv.loc[p['sources'],'retained'].tolist()
            runs.append(done)
    pd.DataFrame(runs).to_csv(OUT/'runs.csv',index=False)

def score(folds,arms):
    rows=[dict(np.load(k.C/f'rows{j}.npz')) for j in range(2)]
    y=np.load(k.C/'y1.npy')
    scores=[]
    parts=defaultdict(list)
    for f in folds:
        z=np.load(k.C/f'f{f}.npz')
        for j,r in enumerate(rows):
            files={a:dict(np.load(folder(a,f)/f'test{j}.npz')) for a in arms}
            ix=np.concatenate([z[f'{j}_{q}'] for q in QUADRANTS])
            for t in files.values():
                assert np.array_equal(t['index'],ix)
                if j:assert np.array_equal(t['mask'],r['mask'][ix])
                n=len(z[f'{j}_both_unseen'])
                np.testing.assert_allclose(t['pure'][-n:],t['prior'][-n:],rtol=0,atol=0 if j else 3e-7)
            cursor=0
            for q in QUADRANTS:
                query=z[f'{j}_{q}']
                sl=slice(cursor,cursor+len(query))
                cursor=sl.stop
                for dim in (range(4) if j else [-1]):
                    name=KFUNC_NAMES[dim] if j else 'expression24'
                    metric=name+('_mae' if j else '_pcc')
                    m=r['mask'][query,dim].astype(bool) if j else np.ones(len(query),bool)
                    idx=query[m]
                    raw={}
                    for path in PATHS:
                        for a,t in files.items():
                            rec=dict(fold=f,arm=a,path=path,quadrant=q,endpoint=name,n=len(idx))
                            if len(idx):
                                if j:
                                    pred=t[path][sl,dim][m]
                                    truth=y[idx,dim]
                                    value=np.abs(pred-truth)
                                    rec.update(mae=value.mean(),mse=np.mean(value**2),spearman=safe_spearman(truth,pred))
                                    if dim==0 and (truth<=.5).any():
                                        rec['strong_mae']=value[truth<=.5].mean()
                                else:
                                    value=t[path][sl]
                                    rec.update(pcc=value.mean(),mse=t[path+'_mse'][sl].mean())
                                assert np.isfinite(value).all() and np.isfinite(rec['mse'])
                                raw[a,path]=value.astype('d')
                            scores.append(rec)
                    if len(idx):
                        diff=pd.DataFrame({f'{p}_{a}_minus_{b}':raw[a,p]-raw[b,p] for p in PATHS
                                           for i,a in enumerate(arms) for b in arms[:i]})
                        diff['weight']=1.
                        parts[q,metric].append(diff.groupby(r['group'][idx]).sum().rename_axis('group')/len(idx))
        z.close()
    df=pd.DataFrame(scores)
    g=df.groupby(['arm','path','quadrant','endpoint'])
    summary=g[['mae','pcc','mse','spearman','strong_mae']].mean().join(g.n.apply(lambda x:(x>0).sum()).rename('valid_folds')).reset_index()
    print(summary.assign(score=summary.pcc.fillna(summary.mae)).query('path=="pure"').pivot(index=['quadrant','arm'],columns='endpoint',values='score').round(5).to_string(),flush=True)
    if len(folds)!=5 or len(arms)!=len(ARMS):return
    ci=contrast(parts)
    tab=summary.set_index(['arm','path','quadrant','endpoint'])
    for row in ci.itertuples():
        p,a,_,b=row.contrast.split('_')
        name,metric=row.metric.rsplit('_',1)
        assert abs(tab.loc[(a,p,row.quadrant,name),metric]-tab.loc[(b,p,row.quadrant,name),metric]-row.delta)<1e-6
    df.to_csv(OUT/'scores.csv',index=False)
    summary.to_csv(OUT/'summary.csv',index=False)
    ci.to_csv(OUT/'contrasts.csv',index=False)

if __name__=='__main__':
    verify()
    score(range(5),list(ARMS))
