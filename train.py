"""Full-scale training. Fold 5 is reserved for all-row refit, not evaluation."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
from pathlib import Path
import argparse,math,time,json,copy,gc
import numpy as np
import torch
from torch.nn import functional as F
from fusion import Fusion
from src.config import QUADRANTS,SEEDS

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out'
CACHE=ROOT/'cache'
BS=(2048,4096)
P=256
EPOCHS=40
LR=.002
def gpu(x):
    return torch.as_tensor(x,device='cuda')

def load_common():
    with np.load(CACHE/'common.npz') as z:
        common={'chem':gpu(z['chem']),'cc':gpu(z['cc'])}
    common['tables']=[]
    for j in range(2):
        with np.load(CACHE/f'rows{j}.npz') as z:
            tab={k:gpu(z[k]) for k in ('cell','drug','ld')}
        tab['y']=gpu(np.load(CACHE/f'y{j}.npy'))
        common['tables'].append(tab)
    return common

class Data:
    def __init__(self,common,f):
        self.fold=f
        with np.load(CACHE/f'f{f}.npz') as archive:
            z={k:gpu(archive[k]) for k in archive.files}
        self.stats={k:v for k,v in z.items() if k.endswith(('mean','sd','_mu'))}
        self.chem=common['chem'].clone()
        self.chem[:,3072:]=((self.chem[:,3072:]-z['dense_mean'])/z['dense_sd']).clamp(-5,5)
        self.cc=((common['cc']-z['cc_mean'])/z['cc_sd']).clamp(-5,5)
        self.t=[]
        for j,r in enumerate(common['tables']):
            cols={k[2:]:v for k,v in z.items() if k.startswith(str(j)+'_')}
            x=(r['ld']-z['dose_mean'])/z['dose_sd']
            cols.update(dose=torch.stack([x,x*x],1),cell=r['cell'],drug=r['drug'],
                        y=(r['y']-cols['mu'])/cols['sd'],
                        priors=[gpu(np.load(CACHE/f'f{f}_{j}_{k}.npy')) for k in range(3)],
                        links=[(z[f'links{j}{k}'],z[f'pos{j}{k}']) for k in (0,1)])
            self.t.append(cols)
        self.steps=max(math.ceil(len(t['train'])/n) for t,n in zip(self.t,BS))
    def inputs(self,j,i):
        t=self.t[j]
        return self.cc[t['cell'][i]],self.chem[t['drug'][i]],t['dose'][i]
    def priors(self,j,i):
        t=self.t[j]
        return [t['meta'][i]]+[v[i].float() for v in t['priors']]
    def epoch(self,seed,ep):
        gen=torch.Generator(device='cuda').manual_seed(seed*10000+ep)
        ans=[]
        for j,t in enumerate(self.t):
            def batches(n,batch):
                return torch.cat([torch.randperm(n,device='cuda',generator=gen)
                                  for _ in range(math.ceil(self.steps*batch/n))])[:self.steps*batch].view(self.steps,batch)
            ans.append(batches(len(t['train']),BS[j]))
            for k in range(2):
                ans.append(batches(len(t['links'][k][0]),P))
        return torch.cat(ans,1).contiguous()

def mask_prior(inputs,u):
    # 60% full, 15% hide cell, 15% hide compound, 10% hide both.
    meta,b0,b1,b2=inputs
    kd=(u<.75).float()
    kc=((u<.60)|((u>=.75)&(u<.90))).float()
    masked=torch.cat([meta[:,:9]*kd,meta[:,9:11]*kc,meta[:,11:]],1)
    return masked,b0*kd,b1*kd,b2*kc

def batch_loss(net,data,flat,arm,mask=None):
    ii=flat.split((BS[0],P,P,BS[1],P,P))
    rows=[]; maps=[]; feat=[]
    for j,t in enumerate(data.t):
        r=t['train'][ii[j*3]]
        rows.append(r)
        maps.append([(ind[ii[j*3+k+1]],pos[ii[j*3+k+1]]) for k,(ind,pos) in enumerate(t['links'])])
        # Equal student input sizes, initialization and dropout usage for all ablations.
        feat.append(data.inputs(j,torch.cat([r,maps[j][1-j][0][:,0]])))
    student=net.student
    latent=student.shared(*[torch.cat(x) for x in zip(*feat)]).split([n+P for n in BS])
    losses=[]
    for j,t in enumerate(data.t):
        h=student.head[j](latent[j])
        pred=student.output[j](h[:-P]).float()
        prior_inputs=data.priors(j,rows[j])
        if mask is not None:
            prior_inputs=mask_prior(prior_inputs,mask[j])
        hist,gate=net.adapt[j](h[:-P],pred,*prior_inputs)
        target=t['y'][rows[j]]
        w=t['weight'][ii[j*3]]
        def mse(x,y):
            return ((x-y).square().mean(1)*w).sum()/w.sum()
        # Explicitly optimize the pure path on all samples. Teach it from the adaptive branch.
        supervised=.55*mse(pred,target)+.45*mse(hist,target)
        distill=.08*mse(pred,hist.detach())
        jl=pred.new_zeros(())
        if arm!='no_jepa':
            k=1-j
            own,op=maps[j][j]
            cross,cp=maps[j][k]
            def knots(y,index):return y[torch.cat([index[:,1],index[:,2]])]
            jl=net.teacher.loss(j,h[-P:],feat[j][2][-P:],t['y'][cross[:,0]],
                knots(data.t[k]['y'],cross),cp,(t['y'][own[:,0]],knots(t['y'],own)),op,arm=='fixed')
        losses.extend([supervised,distill,jl])
    return torch.stack(losses)

@torch.no_grad()
def predict(net,data,j,ix):
    net.eval()
    pieces=[]
    for ids in ix.split(8192):
        s=net.student
        h=s.head[j](s.shared(*data.inputs(j,ids)))
        pure=s.output[j](h)
        prior,g=net.adapt[j](h,pure,*data.priors(j,ids))
        pieces.append((pure,prior,g))
    return [torch.cat(a) for a in zip(*pieces)]

@torch.no_grad()
def validate(net,data):
    losses=[]
    for j,t in enumerate(data.t):
        q=t['val']
        yp,ya,_=predict(net,data,j,q)
        losses.extend([F.mse_loss(p,t['y'][q]) for p in [yp,ya]])
    return torch.stack(losses).cpu().numpy().reshape(2,2)

def save_model(net,data,path,epoch,arm,seed):
    model={k:v.detach().cpu() for k,v in net.state_dict().items() if not k.startswith('teacher.')}
    payload=dict(model=model,stats={k:v.cpu() for k,v in data.stats.items()},
                 epoch=epoch,arm=arm,fold=data.fold,seed=seed)
    torch.save(payload,path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path)

@torch.no_grad()
def test(net,data,folder):
    for j,t in enumerate(data.t):
        saved=torch.load(folder/f'best{j}.pt',map_location='cuda',weights_only=True)
        missing=net.load_state_dict(saved['model'],strict=False)
        assert not missing.unexpected_keys and all(k.startswith('teacher.') for k in missing.missing_keys)
        idx=torch.cat([t[k] for k in QUADRANTS])
        p,a,g=predict(net,data,j,idx)
        # Save scores and the scalar readout, with exact upstream ordering recorded.
        y=t['y'][idx]*t['sd']+t['mu']
        scores={'index':idx,'weights':g}
        for key,pred in [('pure',p),('prior',a)]:
            yp=pred*t['sd']+t['mu']
            if j==0:
                scores[key]=F.cosine_similarity(yp-yp.mean(1,keepdim=True),y-y.mean(1,keepdim=True),dim=1)
                scores[key+'_mse']=(yp-y).square().mean(1)
            else:
                scores[key]=(yp-y).abs().flatten()
                scores[key+'_pred']=yp.flatten()
        outputs={k:v.cpu().numpy() for k,v in scores.items()}
        assert all(np.isfinite(x).all() for x in outputs.values())
        np.savez(folder/f'test{j}.npz',**outputs)

def train(data,seed,arm,smoke=False):
    f=data.fold
    folder=OUT/('smoke' if smoke else f'{arm}_f{f}_s{seed}')
    folder.mkdir(exist_ok=True)
    if not smoke and (folder/'done.json').exists():return
    start=time.monotonic()
    torch.manual_seed(seed)
    net=Fusion().cuda()
    lr=torch.tensor(LR,device='cuda')
    optim=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.001,fused=True,capturable=True)
    static=torch.empty(sum(BS)+4*P,device='cuda',dtype=torch.long)
    masks=None
    if arm in ('masked','fixed','no_jepa'):
        masks=[torch.empty((n,1),device='cuda') for n in BS]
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
    best=np.full(2,np.inf)
    best_ep=[0,0]
    log=[]
    if f==5:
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
        sums=torch.zeros(6,device='cuda')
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
        for j in range(2):
            if (f==5 and ep==best_ep[j]) or (f!=5 and val[j].mean()<best[j]):
                if f!=5:
                    best[j]=val[j].mean()
                    best_ep[j]=ep
                save_model(net,data,folder/f'best{j}.pt',ep,arm,seed)
        if ep in (1,2) or ep%10==0 or ep==epochs:
            print(folder.name,ep,round(time.monotonic()-start,2),np.round(train_losses,5),None if f==5 else val.round(5).ravel(),best_ep,flush=True)
    (folder/'history.json').write_text(json.dumps(log,indent=1))
    if f!=5:test(net,data,folder)
    elif arm=='masked':torch.save(net.teacher.state_dict(),folder/'teacher_final.pt')
    result=dict(epochs=best_ep,elapsed=time.monotonic()-start,steps=data.steps,seed=seed,arm=arm,fold=f)
    print('DONE',folder.name,result,flush=True)
    (folder/'done.json').write_text(json.dumps(result))

def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--folds',type=int,nargs='+',default=list(range(6)))
    ap.add_argument('--controls',action='store_true')
    ap.add_argument('--masked',action='store_true')
    opt=ap.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        common=load_common()
        for f in ([0] if opt.smoke else opt.folds):
            print('loading',f,flush=True)
            data=Data(common,f)
            jobs=[(s,'fusion') for s in SEEDS] if not opt.controls else [(42,'no_jepa'),(42,'fixed')]
            if opt.masked:jobs=[(s,'masked') for s in SEEDS]
            if opt.smoke:jobs=jobs[:1]
            if opt.controls and f==5:break
            for seed,arm in jobs:
                train(data,seed,arm,opt.smoke)
                torch.cuda.synchronize()
                gc.collect()
                torch.cuda.empty_cache()
            del data
            gc.collect()
            torch.cuda.empty_cache()
if __name__=='__main__':run()
