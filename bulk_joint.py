"""Additional cross-endpoint supervision at measured single-replicate LINCS 24 h doses."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
import json,hashlib,time,gc,math,argparse
import bulk_train as bulk
import bulk_all as base
from bulk_all import C,K,OUT,ROOT,SEED,k,gpu,KFusion,load,save_model,optimize,pairs
from prepare import links
from src.kdata import sha256_file

BATCH=384

def signature():
    h=hashlib.sha256(base.signature().encode())
    for p in (ROOT/'bulk_joint.py',OUT/'joint_hashes.json'):h.update(p.read_bytes())
    return h.hexdigest()

def prepare():
    x=np.load(C/'features.npz')
    old=np.load(K/'common.npz')
    mapping=pd.Index(x['drugs']).get_indexer(old['drugs'])
    assert mapping.min()>=0
    a=dict(np.load(C/'extra_expression.npz'))
    e=SimpleNamespace(cell_idx=a['c'],drug_idx=a['d'],dose_uM=a['dose'])
    ekey=a['c']*100000+a['d']
    keys=np.unique(ekey[a['t']==24])
    r=dict(np.load(K/'rows1.npz'))
    base_idx=np.flatnonzero(np.isin(r['cell'].astype('int64')*100000+mapping[r['drug']],keys))
    vals=np.load(K/'y1.npy')[base_idx]
    bits=np.zeros(len(base_idx),'uint8')
    for f in range(6):
        with np.load(K/f'f{f}.npz') as z:
            bits|=(np.isin(base_idx,z['1_train']).astype('uint8')<<f)
    base_rows=pd.DataFrame(dict(c=r['cell'][base_idx],d=mapping[r['drug'][base_idx]],dose=r['dose'][base_idx],
                                assay=r['assay'][base_idx],bits=bits))
    for j in range(4):base_rows[str(j)]=np.where(r['mask'][base_idx,j],vals[:,j],0.)
    tables=[base_rows]
    for name,dim in [('ctrp_extra',0),('secondary_extra',1),('secondary_new_drugs',1)]:
        with np.load(C/(name+'.npz')) as z:
            c,d=z['c'].astype('int64'),z['d']
            i=np.flatnonzero(np.isin(c*100000+d,keys))
            frame=pd.DataFrame(dict(c=c[i],d=d[i],dose=z['dose'][i],assay=dim,bits=np.load(C/(name+'_bits.npy'))[i]))
            for j in range(4):frame[str(j)]=z['y'][i,0] if j==dim else 0.
            tables.append(frame)
    rows=pd.concat(tables,ignore_index=True)
    t=SimpleNamespace(cell_idx=rows.c.to_numpy('int64'),drug_idx=rows.d.to_numpy('int64'),dose_uM=rows.dose.to_numpy())
    mask=np.array([[1,0,0,0],[0,1,0,0],[0,0,1,1]],'f')[rows.assay]
    y=rows[list('0123')].to_numpy('f')
    assert np.isfinite(y).all()
    checks={}
    counts=[]
    for f in range(6):
        i=np.flatnonzero(((a['bits']&(1<<f))>0)&(a['t']==24))
        allow=(rows.bits.to_numpy()&(1<<f))>0
        grids=np.zeros((len(a['c']),3,2),int)
        pos=np.zeros((len(a['c']),3,3),'f')
        active=np.zeros((len(a['c']),3),'f')
        for j in range(3):
            pool=np.flatnonzero(allow&(rows.assay.to_numpy()==j))
            pairs0,p=links(e,t,i,pool,False)
            q,l,h=pairs0.T
            assert np.array_equal(ekey[q],t.cell_idx[l]*100000+t.drug_idx[l])
            assert np.array_equal(ekey[q],t.cell_idx[h]*100000+t.drug_idx[h])
            assert (t.dose_uM[l]<=e.dose_uM[q]).all() and (t.dose_uM[h]>=e.dose_uM[q]).all()
            grids[q,j]=pairs0[:,1:]
            pos[q,j]=p
            active[q,j]=1
        q=np.flatnonzero(active.any(1))
        assert np.isin(q,i).all()
        u=grids[q]
        u[active[q]==0]=u[active[q]>0][0]
        assert allow[u].all()
        # Even masked slots refer only to authorized training rows.
        target=y.copy()
        if f==5:
            corrected=np.load(C/'corrected.npz')['y']
            ids=np.flatnonzero(base_idx<len(corrected))
            target[ids,0]=corrected[base_idx[ids]]
        path=C/f'joint_f{f}.npz'
        np.savez(path,q=q,y=target[u],mask=mask[u],pos=pos[q],active=active[q])
        checks[f]=sha256_file(path)
        old_n=len(np.load(C/f'paired_f{f}.npz')['eq'])
        counts.append([f,len(i),len(q),old_n,old_n+len(q),*active.sum(0).astype(int)])
        print(counts[-1],flush=True)
    assert counts[-1][4]==60394
    pd.DataFrame(counts,columns=['fold','eligible','added','old','combined','CTRP','PRISM','HMS']).to_csv(OUT/'joint.csv',index=False)
    (OUT/'joint_hashes.json').write_text(json.dumps(checks))

class Cross:
    def __init__(self,data,raw):
        f=data.fold
        path=C/f'joint_f{f}.npz'
        assert sha256_file(path)==json.loads((OUT/'joint_hashes.json').read_text())[str(f)]
        with np.load(path) as a:
            self.pos,self.active=gpu(a['pos']),gpu(a['active'])
            m=gpu(a['mask'])
            t=data.t[1]
            self.table={'mask':m,'y':m*((gpu(a['y'])-t['mu'])/t['sd'])}
            q=gpu(a['q'])
        self.n=len(q)
        assert self.n<=data.steps*BATCH
        a=raw[2]
        self.c,self.d=a['c'][q],a['d'][q]
        ld=(a['dose'][q].log10()-data.z['dose_mean'])/data.z['dose_sd']
        self.dose=torch.stack([ld,ld.square()],1)
        self.e={'y':(a['y'][q]-data.z['0_mu'])/data.z['0_sd']}
        self.static=torch.empty(BATCH,device='cuda',dtype=torch.long)
    def order(self,ep,steps):
        g=torch.Generator(device='cuda').manual_seed(SEED*751+ep)
        n=steps*BATCH
        return torch.randperm(self.n,device='cuda',generator=g).repeat(math.ceil(n/self.n))[:n].view(steps,BATCH)
    def loss(self,net,extra):
        i=self.static
        s,t=net.student,net.teacher
        dose=self.dose[i]
        h=s.shared(extra.cc[self.c[i]],extra.chem[self.d[i]],dose)
        ze=t.encode(0,self.e,i)
        p,m=self.pos[i],self.active[i]
        zf=t.combine(t.interp(1,self.table,i,p,False),p,m)
        w=(m/(1+p[...,1].square())).amax(1)
        return t.direction(0,s.head[0](h),dose,zf,ze,w)+t.direction(1,s.head[1](h),dose,ze,zf,w)

def fit(common,raw,f):
    token=signature()
    folder=OUT/f'joint_f{f}_s42'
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
    extra=base.Extra(data,raw)
    cross=Cross(data,raw)
    print(folder.name,extra.n,extra.batch,flush=True)
    best_ep=[0]*5
    if f==5:
        chosen=[json.loads((OUT/f'joint_f{i}_s42/done.json').read_text()) for i in range(5)]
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
        joint=cross.loss(net,extra)
        return torch.cat([parts,weak.view(1),joint.view(1)]),.5*(parts.sum()+.18*weak+.01*joint)
    def steps(ep):
        net.train()
        ids=data.epoch(SEED,ep)
        order=extra.order(ep,data.steps)
        queries=cross.order(ep,data.steps)
        for it in range(data.steps):
            extra.static.copy_(order[it])
            cross.static.copy_(queries[it])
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
            if ep==best_ep[j]:save_model(net,data,folder/f'best{j}.pt',ep,'joint',SEED)
        if ep==1 or ep%10==0 or ep==epochs:print(folder.name,'K4',ep,best_ep,flush=True)
    schedule=[k.TRAIN_CFG['lr']*min(ep/3,1)*(.18+.82*math.cos(.5*math.pi*(ep-1)/k.EPOCHS)**2) for ep in range(1,epochs+1)]
    optimize([*net.parameters(),*extra.parameters()],loss_fn,schedule,steps,callback)
    (folder/'history.json').write_text(json.dumps(log,indent=1))
    if f!=5:k.test(net,data,folder)
    else:torch.save(net.teacher.state_dict(),folder/'teacher_final.pt')
    torch.save(extra.state_dict(),folder/'time_shift_final.pt')
    assert token==signature()
    info=dict(queries=cross.n,extra_rows=extra.n,extra_batch=extra.batch,epochs=best_ep,elapsed=time.monotonic()-start,steps=data.steps,fold=f,arm='joint',seed=SEED,signature=token)
    (folder/'done.json').write_text(json.dumps(info))
    print('DONE',folder.name,round(info['elapsed'],2),'seconds',torch.cuda.max_memory_allocated()/2**30,'GiB',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--folds',type=int,nargs='+',default=list(range(6)),choices=range(6))
    parser.add_argument('--prepare',action='store_true')
    opt=parser.parse_args()
    if opt.prepare:
        prepare()
        raise SystemExit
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
