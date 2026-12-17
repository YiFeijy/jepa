"""Recompute native metrics and chemical-group paired differences on identical test rows."""
from collections import defaultdict
from kreport import contrast,KFUNC_NAMES,QUADRANTS
from query_train import OUT,run_dir,ARMS,signature,read,EPOCHS,folder,SEED
from query_bank import K
from query_warm import NEW,TUNE,version
from query_sweep import fingerprint
EXTRA=(*NEW,"sweep")
from bulk_ranking import by_group
import numpy as np
import pandas as pd

def report():
    runs=[]
    full=[]
    table=[]
    ranking=[]
    parts=defaultdict(list)
    for a in (*ARMS,*EXTRA):
        token=version() if a in EXTRA else signature()
        epochs=[]
        for f in range(6):
            d=run_dir(f,a)
            done=read(d/'done.json')
            h=read(d/'history.json')
            assert done['signature']==token and done['seed']==SEED and done['fold']==f
            assert np.isfinite([r['loss'] for r in h]).all()
            if f<5:
                scores=np.array([r['val'] for r in h])@np.array([.5,.26,.17,.035,.035])
                assert np.isfinite(scores).all() and len(h)==(TUNE if a in EXTRA else EPOCHS)
                assert np.argmin(scores)+1==done['epoch']
                epochs.append(done['epoch'])
            else:assert len(h)==done['epoch']==int(np.median(epochs)) and all(v['val'] is None for v in h)
            bank=done.pop('banks')
            if a=='sweep':
                meta=read(d/'sweep.json')
                assert meta['fingerprint']==fingerprint()
                for b,v in zip(bank,meta['coverage']):
                    assert v['queries']==b['n'] and v['with_neighbor']<=b['n']
                    full.append(dict(fold=f,**v))
                done['sweep_signature']=meta['fingerprint']
                done['elapsed_including_sweep']=meta['elapsed']
            runs.append(dict(**done,n_e=bank[0]['n'],n_f=bank[1]['n']))
    pd.DataFrame(full).to_csv(OUT/'sweep_coverage.csv',index=False)
    pd.DataFrame(runs).to_csv(OUT/'runs.csv',index=False)
    truth=np.load(K/'y1.npy')
    for f in range(5):
        dirs={a:run_dir(f,a) for a in (*ARMS,*EXTRA)}
        dirs['joint']=folder('joint',f)
        z=np.load(K/f'f{f}.npz')
        for j in [0,1]:
            r=dict(np.load(K/f'rows{j}.npz'))
            pred={a:dict(np.load(d/f'test{j}.npz')) for a,d in dirs.items()}
            offset=0
            for q in QUADRANTS:
                ix=z[f'{j}_{q}']
                block=slice(offset,offset+len(ix))
                offset=block.stop
                for v in pred.values():
                    assert np.array_equal(v['index'][block],ix)
                    if j:assert np.array_equal(v['mask'][block],r['mask'][ix])
                for dim in (range(4) if j else [-1]):
                    name=KFUNC_NAMES[dim]+'_mae' if j else 'expression24_pcc'
                    m=r['mask'][ix,dim].astype(bool)
                    i=ix[m]
                    if not len(i):continue
                    values={}
                    for a,v in pred.items():
                        if j:
                            y=truth[i,dim]
                            p=v['pure'][block,dim][m]
                            val=abs(p-y)
                            mse=(val**2).mean()
                        else:
                            val=v['pure'][block]
                            mse=v['pure_mse'][block].mean()
                        assert np.isfinite(val).all()
                        values[a]=val.astype(float)
                        table.append([a,f,q,name,len(i),values[a].mean(),mse])
                    if dim in [0,1]:
                        x=pd.DataFrame(dict(drug=r['drug'][i],dose=r['ld'][i].astype(float).round(2),cell=r['cell'][i],truth=y))
                        for a,v in pred.items():x[a]=v['pure'][block,dim][m]
                        rho=by_group(x)
                        for a,r1 in rho.mean().items():ranking.append([a,f,q,name[:-4],len(rho),r1])
                    diff=pd.DataFrame({a+'_minus_'+b:values[a]-values[b] for a,b in [
                        ('soft','joint'),('soft','no_bank'),('no_bank','joint'),('warm','joint'),('warm','permuted'),('warm','soft'),('sweep','warm'),('sweep','joint')]})
                    diff['weight']=1.
                    parts[q,name].append(diff.groupby(r['group'][i]).sum().rename_axis('group')/len(i))
        z.close()
    df=pd.DataFrame(table,columns=['arm','fold','quadrant','metric','n','score','mse'])
    df.to_csv(OUT/'scores.csv',index=False)
    s=df.groupby(['quadrant','metric','arm']).score.mean().unstack()
    print(s.round(6).to_string(),flush=True)
    s.to_csv(OUT/'summary.csv')
    ci=contrast(parts)
    for rec in ci.itertuples():
        a,b=rec.contrast.split('_minus_')
        x=s.loc[(rec.quadrant,rec.metric)]
        assert abs(x[a]-x[b]-rec.delta)<1e-7
    print(ci.query('low*high>0 and contrast=="soft_minus_no_bank"').round(6).to_string(index=False))
    ci.to_csv(OUT/'contrasts.csv',index=False)
    rank=pd.DataFrame(ranking,columns=['arm','fold','quadrant','endpoint','groups','rho'])
    rank.to_csv(OUT/'ranking_folds.csv',index=False)
    rank.groupby(['quadrant','endpoint','arm']).rho.mean().unstack().to_csv(OUT/'ranking.csv')
if __name__=='__main__':report()
