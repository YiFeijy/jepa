"""Train K4 using fold-only validation and full-data refitting. Entrypoint via run_gpu.sh k4."""
import argparse,math,time,json,hashlib,gc
import numpy as np
import torch
from kprepare import C,OUT,ROOT,version
from kfusion import KFusion
from train import gpu,mask_prior,save_model
from src.kconfig import TRAIN_CFG,QUADRANTS,SEEDS
# A larger batch for full-data training; every observed row occurs each epoch.
B=(2048,4608,3072,128)
P=(256,256,256,256,64)
EPOCHS=TRAIN_CFG['max_epochs']

def signature():
    manifest=json.loads((C/'ready.json').read_text())
    assert manifest.get('version')==version(), 'rebuild K4 cache'
    h=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode())
    for file in ('ktrain.py','kfusion.py','fusion.py','train.py'):
        h.update((ROOT/file).read_bytes())
    return h.hexdigest()

def load_common():
    with np.load(C/'common.npz') as z:
        a={k:gpu(z[k]) for k in ('chem','cc')}
    for j in range(2):
        with np.load(C/f'rows{j}.npz') as rows:
            a[j]={k:gpu(rows[k]) for k in ('cell','drug','ld','assay','mask')}
        a[j]['y']=gpu(np.load(C/f'y{j}.npy'))
    return a

class Data:
    def __init__(self,common,f):
        self.fold=f
        with np.load(C/f'f{f}.npz') as archive:
            self.z=z={k:gpu(archive[k]) for k in archive.files}
        self.stats={k:v for k,v in z.items() if k.endswith(('mean','sd','_mu')) and not k.startswith('hms')}
        self.chem=common['chem'].clone()
        self.chem[:,3072:]=((self.chem[:,3072:]-z['dense_mean'])/z['dense_sd']).clamp(-5,5)
        self.cc=((common['cc']-z['cc_mean'])/z['cc_sd']).clamp(-5,5)
        self.dw=gpu(np.asarray(TRAIN_CFG['func_dim_weights'],'f'))
        z['hms_expr']=(z['hms_expr']-z['hms_mu'])/z['hms_sd']
        self.t=[]
        for j in range(2):
            t=common[j].copy()
            t.update({k[2:]:v for k,v in z.items() if k.startswith(str(j)+'_')})
            x=(t['ld']-z['dose_mean'])/z['dose_sd']
            t['dose']=torch.stack([x,x*x],1)
            t['y']=torch.where(t['mask'].bool(),(t['y']-t['mu'])/t['sd'],0.)
            t['priors']=[gpu(np.load(C/f'f{f}_{j}_{k}.npy')) for k in range(3)]
            self.t.append(t)
        a=t['assay'][t['train']]
        self.pools=[torch.arange(len(self.t[0]['train']),device='cuda')]+[torch.where(a==i)[0] for i in range(3)]
        self.steps=max(math.ceil(len(pool)/b) for pool,b in zip(self.pools,B))
        for k in ('eq','frev','eown','fown','hms_rows'):
            self.pools.append(torch.arange(len(z[k]),device='cuda'))

    def inputs(self,j,i):
        t=self.t[j]
        return self.cc[t['cell'][i]],self.chem[t['drug'][i]],t['dose'][i]

    def priors(self,j,i):
        t=self.t[j]
        return [t['meta'][i]]+[v[i].float() for v in t['priors']]

    def epoch(self,seed,ep):
        gen=torch.Generator(device='cuda').manual_seed(seed*10000+ep)
        parts=[]
        for pool,b in zip(self.pools,B+P):
            n=len(pool)
            v=torch.cat([torch.randperm(n,device='cuda',generator=gen)
                         for _ in range(math.ceil(self.steps*b/n))])[:self.steps*b]
            parts.append(pool[v].view(self.steps,b))
        return torch.cat(parts,1).contiguous()

def batch_loss(net,data,flat,arm,masks):
    ei,ci,pi,hi,*aux=flat.split(B+P)
    fi=torch.cat([ci,pi,hi])
    e,t=data.t
    z=data.z
    er=e['train'][ei]
    fr=t['train'][fi]
    eq=z['eq'][aux[0]]
    fq=z['frev'][aux[1],0]
    hr=z['hms_rows'][aux[4]]
    a=data.inputs(0,torch.cat([er,eq]))
    b=data.inputs(1,torch.cat([fr,fq,hr]))
    s=net.student
    shared=s.shared(*[torch.cat(pair) for pair in zip(a,b)])
    # The HMS paired branch uses the same pre-treatment features for both latent heads.
    he=s.head[0](torch.cat([shared[:len(er)+len(eq)],shared[-len(hr):]]))
    hf=s.head[1](shared[len(er)+len(eq):])
    losses=[]
    for j,h,ids,sub in ((0,he,er,ei),(1,hf,fr,fi)):
        tab=data.t[j]
        h=h[:len(ids)]
        p=s.output[j](h).float()
        inp=mask_prior(data.priors(j,ids),masks[j])
        m=tab['mask'][ids]
        hist,_=net.adapt[j](h,p,*(([m] if j else [])+list(inp)))
        y=tab['y'][ids]
        w=tab['weight'][sub,None]*m
        def mse(a,b):
            v=((a-b).square()*w).sum(0)/w.sum(0).clamp_min(1.e-6)
            return (v*data.dw).sum() if j else v.mean()
        supervised=.55*mse(p,y)+.45*mse(hist,y)
        losses.extend([supervised,.08*mse(p,hist.detach())])
    if arm!='no_teacher':
        losses.append(net.teacher(data,he[len(er):],hf[len(fr):],aux,arm=='fixed',arm!='no_pairs'))
    return torch.stack(losses)

@torch.no_grad()
def predict(net,data,j,ix):
    net.eval()
    out=[]
    for i in ix.split(8192):
        s=net.student
        h=s.head[j](s.shared(*data.inputs(j,i)))
        pure=s.output[j](h)
        extra=[data.t[j]['mask'][i]] if j else []
        hist,_=net.adapt[j](h,pure,*extra,*data.priors(j,i))
        out.append(torch.stack([pure,hist]))
    return torch.cat(out,1)

@torch.no_grad()
def validate(net,data):
    parts=[]
    for j,t in enumerate(data.t):
        ix=t['val']
        err=(predict(net,data,j,ix)-t['y'][ix]).square()
        m=t['mask'][ix]
        v=(err*m).sum(1)/m.sum(0)
        parts.append(v if j else v.mean(1,keepdim=True))
    return torch.cat(parts,1).T.cpu().numpy()

def restore(net,path):
    state=torch.load(path,map_location='cuda',weights_only=True)
    miss=net.load_state_dict(state['model'],strict=False)
    assert not miss.unexpected_keys and all(k.startswith('teacher.') for k in miss.missing_keys)

@torch.no_grad()
def test(net,data,folder):
    for j,t in enumerate(data.t):
        ix=torch.cat([t[k] for k in QUADRANTS])
        truth=t['y'][ix]*t['sd']+t['mu']
        result={'index':ix}
        if not j:
            restore(net,folder/'best0.pt')
            pred=predict(net,data,0,ix)*t['sd']+t['mu']
            for key,y in zip(('pure','prior'),pred):
                result[key]=torch.nn.functional.cosine_similarity(y-y.mean(1,True),truth-truth.mean(1,True),dim=1)
                result[key+'_mse']=(y-truth).square().mean(1)
        else:
            # Long-form observations. Predictions outside the recorded assay are never scored.
            array=torch.zeros((2,len(ix),4),device='cuda')
            for d in range(4):
                restore(net,folder/f'best{d+1}.pt')
                keep=t['mask'][ix,d].bool()
                pred=predict(net,data,1,ix[keep])
                array[:,keep,d]=pred[:,:,d]*t['sd'][d]+t['mu'][d]
            result.update(pure=array[0],prior=array[1],mask=t['mask'][ix])
        out={k:v.cpu().numpy() for k,v in result.items()}
        assert all(np.isfinite(x).all() for x in out.values())
        np.savez_compressed(folder/f'test{j}.npz',**out)

def train(data,seed,arm,smoke=False):
    f=data.fold
    folder=OUT/('smoke' if smoke else f'{arm}_f{f}_s{seed}')
    folder.mkdir(exist_ok=True)
    token=signature()
    if not smoke and (folder/'done.json').exists():
        assert json.loads((folder/'done.json').read_text())['signature']==token
        return
    LR=TRAIN_CFG['lr']
    start=time.monotonic()
    torch.manual_seed(seed)
    net=KFusion().cuda()
    lr=torch.tensor(LR,device='cuda')
    optim=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.001,fused=True,capturable=True)
    static=torch.empty(sum(B)+sum(P),device='cuda',dtype=torch.long)
    masks=None
    if not arm=='unmasked':
        masks=[torch.empty((n,1),device='cuda') for n in (B[0],sum(B[1:]))]
        drop_rng=torch.Generator(device='cuda').manual_seed(seed+99991*(f+1))
    def step():
        optim.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            pieces=batch_loss(net,data,static,arm,masks)
            loss=.5*pieces.sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.,foreach=True)
        optim.step()
        return pieces.detach()
    best=np.full(5,np.inf)
    best_ep=[0]*5
    log=[]
    if f==5:
        assert all(json.loads((OUT/f'{arm}_f{k}_s{seed}'/'done.json').read_text())['signature']==token for k in range(5))
        selection=[json.loads((OUT/f'{arm}_f{k}_s{seed}'/'done.json').read_text())['epochs'] for k in range(5)]
        best_ep=np.median(selection,axis=0).astype(int).tolist()
    epochs=2 if smoke else (max(best_ep) if f==5 else EPOCHS)
    graph=torch.cuda.CUDAGraph()
    net.train()
    for ep in range(1,epochs+1):
        net.train()
        ids=data.epoch(seed,ep)
        alpha=LR*min(ep/3,1.)*(.18+.82*math.cos(.5*math.pi*(ep-1)/EPOCHS)**2)
        lr.fill_(alpha)
        sums=torch.zeros(4 if arm=="no_teacher" else 5,device='cuda')
        for it in range(data.steps):
            static.copy_(ids[it])
            if masks is not None:
                for u in masks:u.uniform_(generator=drop_rng)
            if ep==1 and it<4:
                pieces=step()
            else:
                if ep==1 and it==4:
                    with torch.cuda.graph(graph):
                        captured=step()
                graph.replay()
                pieces=captured
            sums.add_(pieces)
        train_losses=(sums/data.steps).cpu().tolist()
        assert np.isfinite(train_losses).all(),train_losses
        val=validate(net,data) if f!=5 else None
        entry=dict(epoch=ep,lr=alpha,loss=train_losses,val=val.tolist() if f!=5 else None)
        log.append(entry)
        for j in range(5):
            if (f==5 and ep==best_ep[j]) or (f!=5 and val[j].mean()<best[j]):
                if f!=5:
                    best[j]=val[j].mean()
                    best_ep[j]=ep
                save_model(net,data,folder/f'best{j}.pt',ep,arm,seed)
        if ep in (1,2) or ep%10==0 or ep==epochs:
            print(folder.name,ep,round(time.monotonic()-start,2),np.round(train_losses,5),None if f==5 else val.round(5).ravel(),best_ep,flush=True)
    (folder/'history.json').write_text(json.dumps(log,indent=1))
    if f!=5:test(net,data,folder)
    elif arm!='no_teacher':torch.save(net.teacher.state_dict(),folder/'teacher_final.pt')
    assert signature()==token
    result=dict(signature=token,epochs=best_ep,elapsed=time.monotonic()-start,steps=data.steps,seed=seed,arm=arm,fold=f)
    print('DONE',folder.name,result,flush=True)
    (folder/'done.json').write_text(json.dumps(result))

def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--folds',type=int,nargs='+',default=list(range(6)),choices=range(6))
    ap.add_argument('--seeds',type=int,nargs='+',default=[42])
    ap.add_argument('--arms',nargs='+',choices=['k4','no_teacher','fixed','no_pairs'],default=['k4'])
    opt=ap.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    print(torch.__version__,torch.cuda.get_device_name(),signature(),flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        common=load_common()
        for f in ([0] if opt.smoke else opt.folds):
            print('loading',f,flush=True)
            data=Data(common,f)
            for arm in opt.arms:
                for seed in opt.seeds:
                    train(data,seed,arm,opt.smoke)
                    torch.cuda.synchronize()
                    print('peak GiB',torch.cuda.max_memory_allocated()/2**30,flush=True)
                    gc.collect()
                    torch.cuda.empty_cache()
            del data
            gc.collect()
            torch.cuda.empty_cache()

if __name__=='__main__':run()
