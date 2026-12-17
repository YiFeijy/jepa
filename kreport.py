"""Paired out-of-fold evaluation in native units, seed matched to the original baseline."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json, argparse
from collections import defaultdict
import numpy as np
import pandas as pd
from src.metrics import safe_spearman
from src.kconfig import QUADRANTS,KFUNC_NAMES
from ktrain import ROOT,OUT,C,signature,EPOCHS

def contrast(parts):
    # Resample chemical groups jointly across all folds. Equal weights per valid fold.
    results=[]
    for (q,met),frames in parts.items():
        z=pd.concat(frames).groupby('group').sum()
        w=z.pop('weight').to_numpy()
        a=z.to_numpy()
        rng=np.random.default_rng(20261217)
        boot=[]
        for _ in range(30):
            n=rng.multinomial(len(w),np.full(len(w),1/len(w)),size=100)
            boot.append((n@a)/(n@w)[:,None])
        ci=np.quantile(np.vstack(boot),[.025,.975],axis=0)
        for i,key in enumerate(z):
            results.append([q,met,key,len(z),len(frames),a[:,i].sum()/w.sum(),*ci[:,i]])
    return pd.DataFrame(results,columns=['quadrant','metric','contrast','groups','folds','delta','low','high'])

def report(folds,seed):
    token=signature()
    rows=[dict(np.load(C/f'rows{j}.npz')) for j in range(2)]
    y=np.load(C/'y1.npy')
    scores=[];parts=defaultdict(list)
    arms=['k4','no_teacher']
    for f in folds:
        z=dict(np.load(C/f'f{f}.npz'))
        old=ROOT/'out'/f'masked_f{f}_s{seed}'
        for arm in arms:
            d=OUT/f'{arm}_f{f}_s{seed}'
            done=json.loads((d/'done.json').read_text())
            hist=json.loads((d/'history.json').read_text())
            val=np.stack([ep['val'] for ep in hist])
            assert done['signature']==token and len(hist)==EPOCHS
            assert (val.mean(2).argmin(0)+1).tolist()==done['epochs']
            assert np.isfinite(val).all() and np.isfinite([ep['loss'] for ep in hist]).all()
        for j,r in enumerate(rows):
            files={a:dict(np.load(OUT/f'{a}_f{f}_s{seed}/test{j}.npz')) for a in arms}
            base=dict(np.load(old/f'test{j}.npz'))
            ix=np.concatenate([z[f'{j}_{q}'] for q in QUADRANTS])
            ci=(r['assay'][ix]==0) if j else np.ones(len(ix),bool)
            assert np.array_equal(base['index'],ix[ci])
            for a,t in files.items():
                assert np.array_equal(t['index'],ix)
                if j: assert np.array_equal(t['mask'],r['mask'][ix])
                n=len(z[f'{j}_both_unseen'])
                np.testing.assert_allclose(t['pure'][-n:],t['prior'][-n:],rtol=0,atol=0 if j else 3e-7)
            cursor=basepos=0
            for q in QUADRANTS:
                query=z[f'{j}_{q}']
                sl=slice(cursor,cursor+len(query))
                cursor=sl.stop
                oldsl=slice(basepos,basepos+ci[sl].sum())
                basepos=oldsl.stop
                for d in (range(4) if j else [-1]):
                    name=KFUNC_NAMES[d] if j else 'expression24'
                    m=r['mask'][query,d].astype(bool) if j else np.ones(len(query),bool)
                    idx=query[m]
                    raw={}
                    metric=name+('_mae' if j else '_pcc')
                    for path in ('pure','prior'):
                        for a in (arms+(['v1'] if d<=0 else [])):
                            rec=dict(fold=f,seed=seed,arm=a,path=path,quadrant=q,endpoint=name,n=len(idx))
                            if len(idx):
                                if j:
                                    pred=base[path+'_pred'][oldsl] if a=='v1' else files[a][path][sl,d][m]
                                    truth=y[idx,d]
                                    err=np.abs(pred-truth)
                                    values=err
                                    rec.update(mae=err.mean(),mse=np.mean(err**2),spearman=safe_spearman(truth,pred))
                                    if d==0 and (truth<=.5).any():
                                        rec['strong_mae']=err[truth<=.5].mean()
                                else:
                                    t,i=(base,oldsl) if a=='v1' else (files[a],sl)
                                    values=t[path][i]
                                    rec.update(pcc=values.mean(),mse=t[path+'_mse'][i].mean())
                                raw[a,path]=values.astype('d')
                            scores.append(rec)
                    if not len(idx):continue
                    diffs={'k4_prior_minus_pure':raw['k4','prior']-raw['k4','pure']}
                    for path in ('pure','prior'):
                        for a in (['no_teacher','v1'] if d<=0 else ['no_teacher']):
                            diffs[path+'_k4_minus_'+a]=raw['k4',path]-raw[a,path]
                    diff=pd.DataFrame(diffs)
                    diff['weight']=1.
                    parts[q,metric].append(diff.groupby(r['group'][idx]).sum().rename_axis('group')/len(idx))
    df=pd.DataFrame(scores)
    cols=['arm','path','quadrant','endpoint']
    g=df.groupby(cols)
    summary=g[['mae','pcc','mse','spearman','strong_mae']].mean().join(g.n.apply(lambda x:(x>0).sum()).rename('valid_folds')).reset_index()
    print(summary.assign(score=summary.pcc.fillna(summary.mae)).query('arm=="k4" and path=="pure"').pivot(index='quadrant',columns='endpoint',values='score').round(5).to_string())
    if len(folds)==5:
        df.to_csv(OUT/'scores.csv',index=False)
        summary.to_csv(OUT/'summary.csv',index=False)
        ci=contrast(parts)
        for row in ci.itertuples():
            if row.contrast=='k4_prior_minus_pure':continue
            path,_,_,ref=row.contrast.split('_',3)
            name,met=row.metric.rsplit('_',1)
            s=summary[(summary.path==path)&(summary.quadrant==row.quadrant)&(summary.endpoint==name)].set_index('arm')
            assert abs((s.loc['k4',met]-s.loc[ref,met])-row.delta)<1e-6
        ci.to_csv(OUT/'contrasts.csv',index=False)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--folds',nargs='+',type=int,default=list(range(5)))
    ap.add_argument('--seed',default=42,type=int)
    opt=ap.parse_args()
    report(opt.folds,opt.seed)
