"""Stage two of the bulk pipeline. Freeze each fold's joint student and fit a token residual."""
import argparse,hashlib,time,gc,json,math
import numpy as np
import torch
from bulk_train import optimize
from query_bank import Inputs,Fold,gpu,OUT,ROOT,SEED,QUADRANTS,folder,read,parent_signature
from query_model import QueryModel,objective

B=(1536,3584,2560,96)
A=192
EPOCHS=10
ARMS=('soft','no_bank')
def run_dir(f,arm):return OUT/f'{arm}_f{f}_s42'

def signature():
    h=hashlib.sha256(parent_signature().encode())
    for name in ('query_train.py','query_model.py','query_bank.py'):
        h.update((ROOT/name).read_bytes())
    return h.hexdigest()

def save(obj,p):
    tmp=p.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(p)

@torch.no_grad()
def predict(model,t,j,ix):
    return torch.cat([model.student(j,t['h'][i],t['pred'][i])[0] for i in ix.split(4096)])

@torch.no_grad()
def validation(model,data):
    out=[]
    for j,t in enumerate(data.tab):
        i=gpu(data.s[f'{j}_val'])
        err=(predict(model,t,j,i)-t['y'][i]).square()
        m=t['mask'][i]
        score=(err*m).sum(0)/m.sum(0).clamp_min(1)
        out.extend([score.mean().item()] if not j else score.tolist())
    return out

@torch.no_grad()
def test(model,data,d):
    for j,t in enumerate(data.tab):
        ix=np.concatenate([data.s[f'{j}_{q}'] for q in QUADRANTS])
        i=gpu(ix)
        pred=predict(model,t,j,i)*data.sd[j]+data.mu[j]
        assert torch.isfinite(pred).all()
        if j:
            mask=t['mask'][i]
            item=dict(pure=(pred*mask).cpu().numpy(),mask=mask.cpu().numpy())
        else:
            truth=t['y'][i]*data.sd[j]+data.mu[j]
            p=torch.nn.functional.cosine_similarity(pred-pred.mean(1,True),truth-truth.mean(1,True))
            item=dict(pure=p.cpu().numpy(),pure_mse=(pred-truth).square().mean(1).cpu().numpy())
        np.savez_compressed(d/f'test{j}.npz',index=ix,**item)

def fit(data,arm,smoke):
    token=signature()
    f=data.f
    directory=OUT/('smoke_'+arm) if smoke else run_dir(f,arm)
    directory.mkdir(exist_ok=True)
    if not smoke and (directory/'done.json').exists():
        assert read(directory/'done.json')['signature']==token
        return
    torch.manual_seed(SEED)
    net=QueryModel().cuda()
    memory=arm=='soft'
    ids=[data.s['0_train']]
    ix=data.s['1_train']
    ass=data.raw.rows[1]['assay'][ix]
    ids.extend(ix[ass==a] for a in range(3))
    pools=[gpu(v) for v in ids]+[torch.arange(len(a[0]),device='cuda') for a in data.anchors]
    sizes=B+(A,A)
    steps=7 if smoke else max(math.ceil(len(x)/b) for x,b in zip(ids,B))
    static=[torch.empty(b,dtype=torch.long,device='cuda') for b in sizes]
    noise=torch.empty(2,2,A*2,16,device='cuda')
    history=[]
    epochs=2 if smoke else EPOCHS
    best=0
    score=np.inf
    if f==5:
        records=[read(run_dir(g,arm)/'done.json') for g in range(5)]
        assert all(r['signature']==token for r in records)
        epochs=int(np.median([r['epoch'] for r in records]))
        best=epochs
    start=time.monotonic()
    def loss():
        e,c,p,h,a,b=static
        parts=torch.stack([net.loss(0,data,e,a,noise[0],memory),net.loss(1,data,torch.cat([c[:96],p[:64],h[:32],c[96:],p[64:],h[32:]]),b,noise[1],memory)])
        return parts,objective(parts)
    def batches(ep):
        net.train()
        gen=torch.Generator(device='cuda').manual_seed(SEED*10000+ep)
        draws=[]
        for pool,b in zip(pools,sizes):
            block=torch.cat([torch.randperm(len(pool),device='cuda',generator=gen) for _ in range(math.ceil(steps*b/len(pool)))])
            draws.append(pool[block[:steps*b]].view(steps,b))
        for step in range(steps):
            for a,v in zip(static,draws):a.copy_(v[step])
            noise.uniform_(generator=gen)
            yield step
    def log(ep,lr,loss):
        nonlocal best,score
        net.eval()
        val=None if f==5 else validation(net,data)
        if val is not None:
            assert np.isfinite(val).all()
            value=.5*val[0]+.5*np.dot(val[1:],[.52,.34,.07,.07])
            if value<score:score,best=value,ep
        history.append(dict(epoch=ep,lr=lr,loss=loss,val=val))
        if ep==best:save(dict(state=net.state_dict(),epoch=ep,signature=token),directory/'model.pt')
        if ep in (1,epochs) or ep%3==0:print(arm,f,'epoch',ep,'best',best,'loss',np.round(loss,4).tolist(),flush=True)
    schedule=[.0012*(.2+.8*math.cos(math.pi*i/(2*EPOCHS))**2) for i in range(epochs)]
    optimize(net.parameters(),loss,schedule,batches,log)
    state=torch.load(directory/'model.pt',map_location='cuda',weights_only=True)
    net.load_state_dict(state['state'])
    assert best==state['epoch'] and token==signature()
    if f<5:test(net,data,directory)
    info=dict(arm=arm,fold=f,epoch=best,steps=steps,seed=SEED,signature=token,banks=data.info,
              parent=read(folder('joint',f)/'done.json')['signature'],elapsed=time.monotonic()-start)
    (directory/'history.json').write_text(json.dumps(history,indent=1))
    (directory/'done.json').write_text(json.dumps(info))
    print('DONE',arm,f,best,round(info['elapsed'],1),torch.cuda.max_memory_allocated()/2**30,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--folds',type=int,nargs='+',choices=range(6),default=list(range(6)))
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    OUT.mkdir(exist_ok=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        raw=Inputs()
        for f in ([0] if args.smoke else args.folds):
            data=Fold(raw,f)
            for arm in args.arms:
                fit(data,arm,args.smoke)
                gc.collect()
            del data
            gc.collect()
            torch.cuda.empty_cache()
