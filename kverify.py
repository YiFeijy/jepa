"""Check training provenance, replay a stratified sample of held-out records on CPU."""
import json
import numpy as np
import pandas as pd
import torch
from kexport import Model,OUT,C,from_rows,tables,DST
from src.kconfig import QUADRANTS
from src.metrics import rowwise_pearson
from kpredict import predict
from ktrain import signature,B

@torch.inference_mode()
def replay(arms,output,signatures):
    cc,chem,_=tables()
    y=[np.load(C/f'y{j}.npy',mmap_mode='r') for j in range(2)]
    samples=[]
    meta=[]
    for arm in arms:
        choices=[]
        for f in range(5 if arm=='no_teacher' else 6):
            d=output/f'{arm}_f{f}_s42'
            info=json.loads((d/'done.json').read_text())
            assert info['signature']==signatures[arm] and info['fold']==f
            meta.append(info)
            if f==5:
                assert np.array_equal(np.median(choices,axis=0),info['epochs'])
                hist=json.loads((d/'history.json').read_text())
                assert len(hist)==max(info['epochs']) and all(p['val'] is None for p in hist)
                assert np.isfinite([p['loss'] for p in hist]).all()
                assert (d/'teacher_final.pt').is_file()
                continue
            choices.append(info['epochs'])
            model=Model([d],signatures[arm]).eval()
            z=np.load(C/f'f{f}.npz')
            for j in range(2):
                archive=dict(np.load(d/f'test{j}.npz'))
                pos=0
                for q in QUADRANTS:
                    n=len(z[f'{j}_{q}'])
                    for dim in ([-1] if not j else range(4)):
                        group=np.arange(pos,pos+n)
                        if j:group=group[archive['mask'][group,dim]>0]
                        if not len(group):continue
                        take=group[np.linspace(0,len(group)-1,min(64,len(group)),dtype=int)]
                        ix=archive['index'][take]
                        raw,h=from_rows(f,j,ix,cc,chem)
                        branch=model.nets[0][dim+1]
                        pure=branch(*raw)
                        prior=branch(*raw,*h[2*j:2*j+2])
                        if q=='both_unseen':torch.testing.assert_close(pure,prior,rtol=0,atol=0)
                        for path,pred in [('pure',pure),('prior',prior)]:
                            value=pred.numpy().ravel() if j else rowwise_pearson(y[j][ix],pred.numpy())
                            ref=archive[path][take,dim] if j else archive[path][take]
                            delta=np.abs(value-ref)
                            assert np.isfinite(delta).all() and delta.mean()<.004
                            samples.append((arm,f,q,dim,path,len(take),delta.mean(),delta.max()))
                    pos+=n
            z.close()
    coverage=pd.read_csv(OUT/'coverage.csv')
    for run in meta:
        stats=coverage.loc[run['fold']]
        assert (run['steps']*np.array(B)>=stats[['expression','assay0','assay1','assay2']].values).all()
    frame=pd.DataFrame(samples,columns=['arm','fold','quadrant','dimension','path','n','mae','max'])
    frame.to_csv(output/'replay.csv',index=False)
    print('OK',len(meta),'runs, CPU vs GPU replay',frame[['mae','max']].max().to_dict())
    return meta

def verify():
    arms=('k4','no_teacher')
    meta=replay(arms,OUT,{a:signature() for a in arms})
    pd.DataFrame(meta).to_csv(OUT/'runs.csv',index=False)
    args=np.load(DST/'example.npz')
    expected=np.load(DST/'reference.npz')
    values=[args[k] for k in ['ccle','chem','dose_uM']]
    for pred,name in zip(predict(*values),['expression24','function']):
        np.testing.assert_allclose(pred,expected[name],atol=1e-5)
if __name__=='__main__':verify()
