"""Portable K=4 inference on pre-dose features. No training data or priors needed."""
from pathlib import Path
import argparse
import numpy as np
import torch

NAMES=('ctrp_pv72','prism_lfc120','hms_r72','hms_g_rel')
DEFAULT=Path(__file__).resolve().parent/'models_kfunc/k4_pure.ts'

def inputs(ccle,chem,dose_uM):
    x,m,d=[torch.as_tensor(v,dtype=torch.float32) for v in (ccle,chem,dose_uM)]
    if d.ndim!=1 or d.numel()==0 or x.shape!=(len(d),978) or m.shape!=(len(d),3284):
        raise ValueError('Expected ccle[N,978], chem[N,3284], dose_uM[N]')
    if not all(t.isfinite().all() for t in (x,m,d)) or not (d>0).all():
        raise ValueError('Use finite features and positive dose_uM')
    return x,m,d

@torch.inference_mode()
def predict(ccle,chem,dose_uM,model=DEFAULT):
    x,m,d=inputs(ccle,chem,dose_uM)
    net=torch.jit.load(str(model),map_location='cpu').eval()
    batches=[net(*batch) for batch in zip(x.split(2048),m.split(2048),d.split(2048))]
    e,f=[torch.cat(items) for items in zip(*batches)]
    if e.shape!=x.shape or f.shape!=(len(d),4) or not (e.isfinite().all() and f.isfinite().all()):
        raise ValueError('Invalid K4 prediction')
    return e.numpy(),f.numpy()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('input')
    parser.add_argument('output')
    parser.add_argument('--model',default=DEFAULT)
    opt=parser.parse_args()
    with np.load(opt.input,allow_pickle=False) as z:
        e,f=predict(z['ccle'],z['chem'],z['dose_uM'],model=opt.model)
    np.savez(opt.output,expression24=e,function=f,function_names=np.asarray(NAMES),
             **{k:f[:,i] for i,k in enumerate(NAMES)})
