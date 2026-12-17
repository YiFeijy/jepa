"""Source-aware expansion of K4. Full auxiliary sweep before JEPA and no new seeds."""
import time, math, gc, json, hashlib, argparse
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import ktrain as k
from kfusion import KFusion
from bulk_split import C,OUT,ROOT,NAMES,K
from train import gpu,save_model
from src.kdata import sha256_file

SEED=42
# Batches cover the largest source without discarding the last partial batch.
BATCH=(6144,4352,2304,3456,192,64,160,96,16,128,16,16,16)
WEIGHT=(.34,.20,.10,.10,.02,.04,.04,.04,.015,.06,.015,.015,.015)
PASSES=4
assert len(NAMES)==len(BATCH)==len(WEIGHT) and abs(sum(WEIGHT)-1)<1e-6

def signature():
    h=hashlib.sha256(k.signature().encode())
    for f in ('bulk_train.py','bulk_split.py','bulk_data.py','bulk_chem.py','bulk_correct.py'):
        h.update((ROOT/f).read_bytes())
    h.update((OUT/'input_hashes.json').read_bytes())
    h.update(sha256_file(C/'corrected.npz').encode())
    return h.hexdigest()

def load_aux():
    hashes=json.loads((OUT/'input_hashes.json').read_text())
    for name,digest in hashes.items():
        assert sha256_file(C/(name+'.npz' if name in NAMES else name))==digest,name
    cc=np.load(C/'features.npz')['cc']
    chem=gpu(np.load(C/'chem.npy'))
    for a,b in ((0,2048),(2048,3072)):
        chem[:,a:b]=F.normalize(chem[:,a:b],dim=1)
    aux=[]
    for name in NAMES:
        with np.load(C/f'{name}.npz') as z:
            aux.append((gpu(z['c']),gpu(z['d']),gpu(z['dose']),gpu(z['y']),gpu(np.load(C/f'{name}_bits.npy'))))
    return gpu(cc),chem,aux

class Auxiliary:
    def __init__(self,raw,data):
        cc,chem,tables=raw
        z=data.z
        self.cc=((cc-z['cc_mean'])/z['cc_sd']).clamp(-5,5)
        self.chem=chem.clone()
        self.chem[:,3072:]=((chem[:,3072:]-z['dense_mean'])/z['dense_sd']).clamp(-5,5)
        self.tables=[]
        self.stats={}
        for j,(c,d,x,y,bits) in enumerate(tables):
            i=torch.where((bits&(1<<data.fold))!=0)[0]
            assert len(i)>0,NAMES[j]
            x,y=x[i],y[i]
            if NAMES[j].startswith('GDSC'):
                # AUC is a curve statistic: encode both log midpoint and tested log width.
                upper=y[:,1]
                assert (upper>x).all()
                mid=.5*(x.log10()+upper.log10())
                width=(upper.log10()-x.log10())[:,None]
                y=y[:,:1]
            else:
                mid=x.clamp(1.e-6,1000).log10()
                width=None
            ld=(mid-z['dose_mean'])/z['dose_sd']
            if j<3:
                dim=int(j>0)
                mu=z['1_mu'][dim]
                sd=z['1_sd'][dim]
            else:
                mu=y.mean(0)
                sd=(y-mu).square().mean().sqrt().clamp_min(1e-5)
            target=(y-mu)/sd
            assert torch.isfinite(target).all()
            self.stats[NAMES[j]]=(mu.cpu(),sd.cpu())
            self.tables.append((c[i],d[i],torch.stack([ld,ld.square()],1),target,width))
        self.n=[len(a[0]) for a in self.tables]
        self.steps=max(math.ceil(n/b) for n,b in zip(self.n,BATCH))

    def order(self,epoch):
        gen=torch.Generator(device='cuda').manual_seed(SEED*10000+epoch)
        pieces=[]
        for n,b in zip(self.n,BATCH):
            v=torch.randperm(n,device='cuda',generator=gen)
            # Exactly one shuffled pass plus cyclic padding. Every example is seen.
            pieces.append(v.repeat(math.ceil(b*self.steps/n))[:b*self.steps].view(self.steps,b))
        return torch.cat(pieces,1).contiguous()

class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        self.aux=nn.ModuleList([nn.Linear(64,1),nn.Linear(64,1),nn.Linear(64,2),
                                nn.Linear(65,1),nn.Linear(65,1)]+[nn.Linear(128,978) for _ in range(5)])

    def forward(self,s,data,flat):
        ids=flat.split(BATCH)
        rows=[(c[i],d[i],dose[i]) for (c,d,dose,_,_),i in zip(data.tables,ids)]
        c,d,x=[torch.cat(t) for t in zip(*rows)]
        latent=s.shared(data.cc[c],data.chem[d],x)
        f,e=latent.split([sum(BATCH[:8]),sum(BATCH[8:])])
        h=s.head[1](f).split(BATCH[:8])+s.head[0](e).split(BATCH[8:])
        losses=[]
        for j,(v,i,(_,_,_,y,width)) in enumerate(zip(h,ids,data.tables)):
            if j<3:
                col=int(j>0)
                pred=s.output[1](v)[:,col:col+1]
            else:
                if width is not None:v=torch.cat([v,width[i]],1)
                pred=self.aux[j-3](v)
            losses.append(F.mse_loss(pred,y[i]))
        return torch.stack(losses)

def optimize(params,loss_fn,schedule,steps,callback):
    """Capture a fixed-shape update, refresh indices on device before each replay."""
    params=list(params)
    lr=torch.tensor(0.,device='cuda')
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=.001,fused=True,capturable=True)
    graph=torch.cuda.CUDAGraph()
    def update():
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            parts,obj=loss_fn()
        obj.backward()
        torch.nn.utils.clip_grad_norm_(params,5.,foreach=True)
        opt.step()
        return parts.detach()
    for ep,alpha in enumerate(schedule,1):
        lr.fill_(alpha)
        total=0
        for it in steps(ep):
            if ep==1 and it<4:
                parts=update()
            else:
                if ep==1 and it==4:
                    with torch.cuda.graph(graph):captured=update()
                graph.replay()
                parts=captured
            total=total+parts
        avg=(total/(it+1)).cpu().tolist()
        assert np.isfinite(avg).all()
        callback(ep,alpha,avg)

def pretrain(net,aux,folder,smoke):
    heads=Heads().cuda()
    w=gpu(np.array(WEIGHT,dtype='f'))
    idx=torch.empty(sum(BATCH),dtype=torch.long,device='cuda')
    def loss_fn():
        parts=heads(net.student,aux,idx)
        return parts,(parts*w).sum()
    def steps(ep):
        ids=aux.order(ep)
        for it in range(8 if smoke else aux.steps):
            idx.copy_(ids[it])
            yield it
    log=[]
    def callback(ep,lr,loss):
        log.append(dict(epoch=ep,loss=loss,lr=lr))
        print(folder.name,'bulk',ep,round(np.dot(WEIGHT,loss),6),flush=True)
    schedule=[.0015,.0015,.001,.00055]
    assert len(schedule)==PASSES
    optimize([*net.student.parameters(),*heads.parameters()],loss_fn,schedule[:1] if smoke else schedule,steps,callback)
    info=dict(sources=NAMES,used=aux.n,steps=8 if smoke else aux.steps,batch=BATCH,weight=WEIGHT,history=log)
    (folder/'pretrain.json').write_text(json.dumps(info,indent=1))
    torch.save(dict(student=net.student.state_dict(),heads=heads.state_dict(),stats=aux.stats),folder/'pretrain.pt')

def fit(common,raw,f,smoke):
    token=signature()
    folder=OUT/('smoke' if smoke else f'bulk_f{f}_s42')
    folder.mkdir(exist_ok=True)
    if not smoke and (folder/'done.json').exists():
        assert json.loads((folder/'done.json').read_text())['signature']==token
        return
    start=time.monotonic()
    print('loading',f,token,flush=True)
    data=k.Data(common,f)
    if f==5:
        with np.load(C/'corrected.npz') as a:
            y,mu,sd,meta,bank=[gpu(a[n]) for n in ['y','mu','sd','meta','bank']]
        t=data.t[1]
        t['y'][:len(y),0]=(y-mu)/sd
        t['mu'][0]=mu[0]
        t['sd'][0]=sd[0]
        t['meta'][:len(y)]=meta
        for j,v in enumerate(t['priors']):v[:len(y),0]=bank[:,j]
    torch.manual_seed(SEED)
    net=KFusion().cuda()
    aux=Auxiliary(raw,data)
    print('added sources',aux.n,'steps',aux.steps,flush=True)
    pretrain(net,aux,folder,smoke)
    del aux
    best_ep=[0]*5
    if f==5:
        chosen=[json.loads((OUT/f'bulk_f{i}_s42/done.json').read_text()) for i in range(5)]
        assert all(z['signature']==token for z in chosen)
        best_ep=np.median([z['epochs'] for z in chosen],axis=0).astype(int).tolist()
    epochs=2 if smoke else (max(best_ep) if f==5 else k.EPOCHS)
    log=[]
    best=np.full(5,np.inf)
    static=torch.empty(sum(k.B)+sum(k.P),device='cuda',dtype=torch.long)
    masks=[torch.empty((n,1),device='cuda') for n in (k.B[0],sum(k.B[1:]))]
    drop_rng=torch.Generator(device='cuda').manual_seed(SEED+99991*(f+1))
    def loss_fn():
        parts=k.batch_loss(net,data,static,'k4',masks)
        return parts,.5*parts.sum()
    def steps(ep):
        net.train()
        ids=data.epoch(SEED,ep)
        for it in range(data.steps):
            static.copy_(ids[it])
            for v in masks:v.uniform_(generator=drop_rng)
            yield it
    def callback(ep,lr,loss):
        val=k.validate(net,data) if f!=5 else None
        if val is not None:assert np.isfinite(val).all()
        log.append(dict(epoch=ep,lr=lr,loss=loss,val=val.tolist() if f!=5 else None))
        for j in range(5):
            if f!=5 and val[j].mean()<best[j]:
                best[j]=val[j].mean()
                best_ep[j]=ep
            if ep==best_ep[j]:save_model(net,data,folder/f'best{j}.pt',ep,'bulk',SEED)
        if ep==1 or ep%10==0 or ep==epochs:print(folder.name,'K4',ep,best_ep,flush=True)
    schedule=[k.TRAIN_CFG['lr']*min(ep/3,1)*(.18+.82*math.cos(.5*math.pi*(ep-1)/k.EPOCHS)**2) for ep in range(1,epochs+1)]
    optimize(net.parameters(),loss_fn,schedule,steps,callback)
    (folder/'history.json').write_text(json.dumps(log,indent=1))
    if f!=5:k.test(net,data,folder)
    else:torch.save(net.teacher.state_dict(),folder/'teacher_final.pt')
    assert token==signature()
    info=dict(epochs=best_ep,elapsed=time.monotonic()-start,steps=data.steps,fold=f,arm='bulk',seed=SEED,signature=token)
    (folder/'done.json').write_text(json.dumps(info))
    print('DONE',folder.name,round(info['elapsed'],2),'seconds',torch.cuda.max_memory_allocated()/2**30,'GiB',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--folds',type=int,nargs='+',default=list(range(6)),choices=range(6))
    opt=parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    with torch.cuda.stream(torch.cuda.Stream()):
        common=k.load_common()
        raw=load_aux()
        for f in ([0] if opt.smoke else opt.folds):
            fit(common,raw,f,opt.smoke)
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
