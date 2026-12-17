"""Add lower-reliability expression supervision to the expanded, paired K4 model."""
import json,time,math,gc,hashlib,argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import bulk_pairs as pairs
import bulk_train as bulk
from bulk_train import C,K,ROOT,OUT,SEED,k,KFusion,gpu,optimize,save_model
from src.kdata import sha256_file

def signature():
    h=hashlib.sha256(pairs.signature().encode())
    for name in ['bulk_all.py','bulk_extra.py','bulk_inventory.py','out_bulk/extra_expression.sha256']:
        h.update((ROOT/name).read_bytes())
    return h.hexdigest()

class Extra(nn.Module):
    """Anchor at 24h. Train separate hidden shifts at other exposure times."""
    def __init__(self,data,raw):
        super().__init__()
        cc,chem,a=raw
        z=data.z
        ix=torch.where((a['bits']&(1<<data.fold))!=0)[0]
        self.n=len(ix)
        self.batch=32*math.ceil(self.n/data.steps/32)
        self.static=torch.empty(self.batch,dtype=torch.long,device='cuda')
        self.cc=((cc-z['cc_mean'])/z['cc_sd']).clamp(-5,5)
        self.chem=chem.clone()
        self.chem[:,3072:]=((chem[:,3072:]-z['dense_mean'])/z['dense_sd']).clamp(-5,5)
        self.c,self.d=a['c'][ix],a['d'][ix]
        self.t=a['t'][ix]
        self.shift=nn.Embedding(49,128,padding_idx=24,device='cuda')
        nn.init.zeros_(self.shift.weight)
        self.weight=torch.where(self.t==24,1.,.5)
        ld=(a['dose'][ix].clamp(1e-6,1000).log10()-z['dose_mean'])/z['dose_sd']
        self.dose=torch.stack([ld,ld.square()],1)
        self.y=(a['y'][ix]-z['0_mu'])/z['0_sd']
        assert torch.isfinite(self.y).all()
    def order(self,ep,steps):
        g=torch.Generator(device='cuda').manual_seed(371*SEED+ep)
        n=steps*self.batch
        return torch.randperm(self.n,device='cuda',generator=g).repeat(math.ceil(n/self.n))[:n].reshape(steps,self.batch)
    def forward(self,s):
        i=self.static
        h=s.shared(self.cc[self.c[i]],self.chem[self.d[i]],self.dose[i])
        pred=s.output[0](s.head[0](h)+self.shift(self.t[i])).float()
        return ((pred-self.y[i]).square().mean(1)*self.weight[i]).mean()

def load():
    p=C/'extra_expression.npz'
    assert sha256_file(p)==(OUT/'extra_expression.sha256').read_text().strip()
    with np.load(p) as z:a={name:gpu(z[name]) for name in ('c','d','t','dose','bits','y')}
    chem=gpu(np.load(C/'chem.npy'))
    for lo,hi in ((0,2048),(2048,3072)):chem[:,lo:hi]=F.normalize(chem[:,lo:hi],dim=1)
    return gpu(np.load(C/'features.npz')['cc']),chem,a

def fit(common,raw,f):
    token=signature()
    folder=OUT/f'all_f{f}_s42'
    folder.mkdir(exist_ok=True)
    if (folder/'done.json').exists():
        assert json.loads((folder/'done.json').read_text())['signature']==token
        return
    parent=OUT/f'bulk_f{f}_s42'
    for _ in range(720):
        if (parent/'pretrain.json').exists() and (parent/'pretrain.pt').exists():break
        time.sleep(2)
    time.sleep(.5)
    log0=json.loads((parent/'pretrain.json').read_text())
    assert len(log0['history'])==bulk.PASSES
    start=time.monotonic()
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
    pairs.extend(data)
    torch.manual_seed(SEED)
    net=KFusion().cuda()
    state=torch.load(parent/'pretrain.pt',map_location='cpu',weights_only=True)
    net.student.load_state_dict(state['student'])
    extra=Extra(data,raw)
    print(folder.name,extra.n,extra.batch,flush=True)
    best_ep=[0]*5
    if f==5:
        chosen=[json.loads((OUT/f'all_f{i}_s42/done.json').read_text()) for i in range(5)]
        assert all(z['signature']==token for z in chosen)
        best_ep=np.median([z['epochs'] for z in chosen],axis=0).astype(int).tolist()
    epochs=(max(best_ep) if f==5 else k.EPOCHS)
    log=[]
    best=np.full(5,np.inf)
    static=torch.empty(sum(k.B)+sum(k.P),device='cuda',dtype=torch.long)
    masks=[torch.empty((n,1),device='cuda') for n in (k.B[0],sum(k.B[1:]))]
    drop_rng=torch.Generator(device='cuda').manual_seed(SEED+99991*(f+1))
    def loss_fn():
        parts=k.batch_loss(net,data,static,'k4',masks)
        weak=extra(net.student)
        return torch.cat([parts,weak.view(1)]),.5*(parts.sum()+.18*weak)
    def steps(ep):
        net.train()
        ids=data.epoch(SEED,ep)
        order=extra.order(ep,data.steps)
        for it in range(data.steps):
            extra.static.copy_(order[it])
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
            if ep==best_ep[j]:save_model(net,data,folder/f'best{j}.pt',ep,'all',SEED)
        if ep==1 or ep%10==0 or ep==epochs:print(folder.name,'K4',ep,best_ep,flush=True)
    schedule=[k.TRAIN_CFG['lr']*min(ep/3,1)*(.18+.82*math.cos(.5*math.pi*(ep-1)/k.EPOCHS)**2) for ep in range(1,epochs+1)]
    optimize([*net.parameters(),*extra.parameters()],loss_fn,schedule,steps,callback)
    (folder/'history.json').write_text(json.dumps(log,indent=1))
    if f!=5:k.test(net,data,folder)
    else:torch.save(net.teacher.state_dict(),folder/'teacher_final.pt')
    torch.save(extra.state_dict(),folder/'time_shift_final.pt')
    assert token==signature()
    info=dict(extra_rows=extra.n,extra_batch=extra.batch,epochs=best_ep,elapsed=time.monotonic()-start,steps=data.steps,fold=f,arm='all',seed=SEED,signature=token)
    (folder/'done.json').write_text(json.dumps(info))
    print('DONE',folder.name,round(info['elapsed'],2),'seconds',torch.cuda.max_memory_allocated()/2**30,'GiB',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--folds',type=int,nargs='+',default=list(range(6)),choices=range(6))
    opt=parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    with torch.cuda.stream(torch.cuda.Stream()):
        common=k.load_common()
        raw=load()
        for f in opt.folds:
            fit(common,raw,f)
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
