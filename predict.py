"""Portable inference with no training data, measured responses or prior tables."""
import argparse
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent

def tensors(ccle,chem,dose):
    x,m,d=[torch.as_tensor(v,dtype=torch.float32) for v in [ccle,chem,dose]]
    if d.ndim!=1 or len(d)==0 or x.shape!=(len(d),978) or m.shape!=(len(d),3284):
        raise ValueError('Expected arrays [N,978], [N,3284], [N] with N>0')
    if not all(t.isfinite().all() for t in (x,m,d)) or not (d>0).all():
        raise ValueError('Use finite features and positive dose_uM')
    return x,m,d

@torch.inference_mode()
def predict(ccle,chem,dose,model=None):
    x,m,d=tensors(ccle,chem,dose)
    net=torch.jit.load(str(model or HERE/'models/masked_pure.ts'),map_location='cpu').eval()
    out=[net(a,b,c) for a,b,c in zip(x.split(4096),m.split(4096),d.split(4096))]
    result=[torch.cat(v) for v in zip(*out)]
    if not all(t.isfinite().all() for t in result): raise ValueError('Non-finite prediction')
    return tuple(v.numpy() for v in result)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input')
    p.add_argument('output')
    p.add_argument('--model')
    args=p.parse_args()
    with np.load(args.input,allow_pickle=False) as z:
        e,v=predict(z['ccle'],z['chem'],z['dose_uM'],args.model)
    np.savez(args.output,expression24=e,ctrp_pv72=v)
