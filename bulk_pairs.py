"""Re-use per-fold bulk pretraining. Extend the JEPA grids with new PRISM secondary drugs."""
import argparse,gc,json,time,hashlib,math
from types import SimpleNamespace
import pandas as pd
import numpy as np
import torch
import ktrain as k
import bulk_train as bulk
from bulk_train import KFusion,SEED,OUT,ROOT,C,K,gpu,save_model,optimize
from prepare import links

def signature():
    h=hashlib.sha256(bulk.signature().encode())
    h.update((ROOT/'bulk_pairs.py').read_bytes())
    return h.hexdigest()

def grid(f):
    old=np.load(K/'common.npz')
    rows=np.load(K/'rows0.npz')
    expr=SimpleNamespace(cell_idx=rows['cell'],drug_idx=rows['drug'],dose_uM=rows['dose'])
    a=dict(np.load(C/'secondary_new_drugs.npz'))
    bits=np.load(C/'secondary_new_drugs_bits.npy')
    full=np.load(C/'features.npz')
    lookup=pd.Index(old['drugs']).get_indexer(full['drugs'])
    z=np.load(K/f'f{f}.npz')
    i=z['0_train']
    keys=expr.cell_idx[i]*100000+expr.drug_idx[i]
    d=lookup[a['d']]
    sub=np.flatnonzero((bits&(1<<f)).astype(bool)&(d>=0)&np.isin(a['c'].astype('int64')*100000+d,keys))
    extra=SimpleNamespace(cell_idx=a['c'][sub].astype('int64'),drug_idx=d[sub],dose_uM=a['dose'][sub])
    j=np.arange(len(sub))
    forward,fp=links(expr,extra,i,j,False)
    reverse,rp=links(extra,expr,j,i,False)
    for left,right,link in [(expr,extra,forward),(extra,expr,reverse)]:
        q,l,h=link.T
        for v in ('cell_idx','drug_idx'):
            x,y=getattr(left,v),getattr(right,v)
            assert np.array_equal(x[q],y[l]) and np.array_equal(x[q],y[h])
        assert (right.dose_uM[l]<=left.dose_uM[q]).all() and (right.dose_uM[h]>=left.dose_uM[q]).all()
    offset=len(np.load(K/'y1.npy',mmap_mode='r'))
    # Union on the expression query row. Other assay knots remain unchanged.
    query,inv=np.unique(np.r_[z['eq'],forward[:,0]],return_inverse=True)
    u,v=np.split(inv,[len(z['eq'])])
    active=np.zeros((len(query),3),'f')
    fields={}
    for field,value in [('knots',forward[:,1:]+offset),('pos',fp)]:
        src=z[field]
        buffer=np.repeat(src[:1],len(query),axis=0)
        buffer[u]=src
        buffer[v,1]=value
        fields[field]=buffer
    active[u]=z['available']
    assert not active[v,1].any()
    active[v,1]=1
    assert active.any(1).all() and np.isin(query,i).all()
    reverse[:,0]+=offset
    info=dict(fold=f,old_forward=len(u),new_assay_support=len(v),forward=len(query),
              old_reverse=len(z['frev']),reverse=len(z['frev'])+len(reverse),new_rows=len(sub))
    fields.update(eq=query,available=active,frev=np.vstack([z['frev'],reverse]),frp=np.vstack([z['frp'],rp]),
                  c=extra.cell_idx,d=extra.drug_idx,dose=extra.dose_uM,y=a['y'][sub,0],source_index=sub)
    np.savez(C/f'paired_f{f}.npz',**fields)
    return info

def extend(data):
    z=data.z
    t=data.t[1]
    with np.load(C/f'paired_f{data.fold}.npz') as a:
        for name in ('eq','knots','pos','available','frev','frp'):
            z[name]=gpu(a[name])
        dose=(gpu(a['dose']).log10()-z['dose_mean'])/z['dose_sd']
        m=torch.zeros((len(dose),4),device='cuda')
        m[:,1]=1
        y=torch.zeros_like(m)
        y[:,1]=(gpu(a['y'])-t['mu'][1])/t['sd'][1]
        for name,tail in [('cell',gpu(a['c'])),('drug',gpu(a['d'])),('dose',torch.stack([dose,dose.square()],1)),
                          ('mask',m),('y',y)]:
            t[name]=torch.cat([t[name],tail])
    # Only the cross-endpoint query samplers and teacher tables are extended.
    for j,key in enumerate(('eq','frev')):
        data.pools[4+j]=torch.arange(len(z[key]),device='cuda')

def fit(common,f):
    token=signature()
    folder=OUT/f'pairs_f{f}_s42'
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
    extend(data)
    torch.manual_seed(SEED)
    net=KFusion().cuda()
    state=torch.load(parent/'pretrain.pt',map_location='cpu',weights_only=True)
    net.student.load_state_dict(state['student'])
    best_ep=[0]*5
    if f==5:
        chosen=[json.loads((OUT/f'pairs_f{i}_s42/done.json').read_text()) for i in range(5)]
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
            if ep==best_ep[j]:save_model(net,data,folder/f'best{j}.pt',ep,'pairs',SEED)
        if ep==1 or ep%10==0 or ep==epochs:print(folder.name,'K4',ep,best_ep,flush=True)
    schedule=[k.TRAIN_CFG['lr']*min(ep/3,1)*(.18+.82*math.cos(.5*math.pi*(ep-1)/k.EPOCHS)**2) for ep in range(1,epochs+1)]
    optimize(net.parameters(),loss_fn,schedule,steps,callback)
    (folder/'history.json').write_text(json.dumps(log,indent=1))
    if f!=5:k.test(net,data,folder)
    else:torch.save(net.teacher.state_dict(),folder/'teacher_final.pt')
    assert token==signature()
    info=dict(epochs=best_ep,elapsed=time.monotonic()-start,steps=data.steps,fold=f,arm='pairs',seed=SEED,signature=token)
    (folder/'done.json').write_text(json.dumps(info))
    print('DONE',folder.name,round(info['elapsed'],2),'seconds',torch.cuda.max_memory_allocated()/2**30,'GiB',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--folds',type=int,nargs='+',default=list(range(6)))
    opt=parser.parse_args()
    if opt.prepare:
        counts=pd.DataFrame([grid(f) for f in range(6)])
        print(counts)
        assert counts.iloc[-1].forward==38409
        counts.to_csv(OUT/'pairs.csv',index=False)
    else:
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32=True
        with torch.cuda.stream(torch.cuda.Stream()):
            common=k.load_common()
            for f in opt.folds:
                fit(common,f)
                torch.cuda.synchronize()
                gc.collect()
                torch.cuda.empty_cache()
