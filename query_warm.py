"""Mechanism check: pretrain a peer-only teacher, then compare aligned vs permuted distillation."""
import gc,math,hashlib,time,json
import torch
import numpy as np
import torch.nn.functional as F
from query_model import QueryModel,error,distance,tokens
from query_train import (OUT,ROOT,SEED,gpu,Fold,Inputs,B,run_dir,save,read,signature,
                         test,validation,optimize,folder)

NEW=('warm','permuted')
R=192
PRE=8
TUNE=8

def version():
    h=hashlib.sha256(signature().encode())
    h.update((ROOT/'query_warm.py').read_bytes())
    return h.hexdigest()

def batches(pools,sizes,static,noise,steps,ep):
    gen=torch.Generator(device='cuda').manual_seed(SEED*10000+ep)
    draws=[]
    for pool,b in zip(pools,sizes):
        ix=torch.cat([torch.randperm(len(pool),device='cuda',generator=gen) for _ in range(math.ceil(steps*b/len(pool)))])
        draws.append(pool[ix[:steps*b]].view(steps,b))
    for step in range(steps):
        for a,v in zip(static,draws):a.copy_(v[step])
        noise.uniform_(generator=gen)
        yield step

def rows(data):
    a=data.s['1_train']
    assay=data.raw.rows[1]['assay'][a]
    return [gpu(data.s['0_train'])]+[gpu(a[assay==k]) for k in range(3)]

def blank(sizes):
    return [torch.empty(b,dtype=torch.long,device='cuda') for b in sizes]

def peer_only(teacher,j,h,peer):
    # The condition can change retrieval weights, but never enters this decoder directly.
    return teacher.cross(j,torch.zeros_like(h),torch.zeros_like(peer),peer)

def warmup(net,data):
    teacher=net.teacher
    pools=rows(data)+[torch.arange(len(a[0]),device='cuda') for a in data.anchors]
    sizes=(R,96,64,32,R,R)
    ids=blank(sizes)
    noise=torch.empty((2,2*R,16),device='cuda')
    steps=max(math.ceil(len(a[0])/R) for a in data.anchors)
    def loss():
        e,c,p,m,a,b=ids
        parts=[]
        for j,sub,q in [(0,e,a),(1,torch.cat([c,p,m]),b)]:
            target=data.tab[j]
            other=data.tab[1-j]
            anchors,knots,pos=data.anchors[j]
            ix=torch.cat([anchors[q],sub])
            c0,d,ld,h,y,mask=[target[k][ix] for k in ('c','d','ld','h','y','mask')]
            actual=teacher.obs(j,y,mask)
            z=tokens(actual)
            rec=error(teacher.decode[j](actual),y,mask).mean()
            shared=error(teacher.head[j](actual[:,:64]),y,mask).mean()
            w=1/(1+pos[q,1].square())
            l=knots[q]
            peer=teacher.interpolate(1-j,other['y'][l],other['mask'][l],pos[q])
            hard,p1=peer_only(teacher,j,h[:R],peer)
            real=((error(p1,y[:R],mask[:R])+.1*distance(hard,z[:R]))*w).mean()
            retrieved,_=teacher.retrieve(1-j,data,c0,d,ld,h,noise[j])
            soft,p2=peer_only(teacher,j,h,retrieved)
            masked=error(p2,y,mask).mean()+.1*distance(soft,z).mean()
            # Align the retrieved opposite response to a measured bracket only on anchors.
            align=(distance(retrieved[:R],peer)*w).mean()
            parts.append(torch.stack([rec+.25*shared,real,masked,align]))
        parts=torch.stack(parts)
        return parts,(parts[:,0]*.2+parts[:,1]+parts[:,2]+.15*parts[:,3]).sum()
    log=[]
    def record(ep,lr,v):
        log.append(dict(epoch=ep,lr=lr,loss=v))
        if ep in (1,PRE):print('warmup',data.f,ep,np.round(v,4).tolist(),flush=True)
    optimize(teacher.parameters(),loss,[.0015]*5+[.00075]*3,
             lambda ep:batches(pools,sizes,ids,noise,steps,ep+180),record)
    teacher.eval().requires_grad_(False)
    return log

def tune(net,data,arm,history0):
    f=data.f
    d=run_dir(f,arm)
    d.mkdir(exist_ok=True)
    token=version()
    start=time.monotonic()
    pools=rows(data)
    steps=max(math.ceil(len(a)/b) for a,b in zip(pools,B))
    static=blank(B)
    noise=torch.empty((2,R,16),device='cuda')
    best=0
    epochs=TUNE
    if f==5:
        chosen=[read(run_dir(i,arm)/'done.json') for i in range(5)]
        assert all(x['signature']==token for x in chosen)
        best=epochs=int(np.median([x['epoch'] for x in chosen]))
    teacher=net.teacher
    def loss():
        e,c,p,m=static
        ix=torch.cat([c[:96],p[:64],m[:32],c[96:],p[64:],m[32:]])
        losses=[]
        for j,i in enumerate([e,ix]):
            t=data.tab[j]
            h=t['h'][i]
            y,mask=t['y'][i],t['mask'][i]
            pred,shared,private=net.student(j,h,t['pred'][i])
            if j:sup=((((pred-y)**2)*mask).sum(0)/mask.sum(0).clamp_min(1)*net.weights).sum()
            else:sup=error(pred,y,mask).mean()
            l=i[:R]
            with torch.no_grad():
                peer,conf=teacher.retrieve(1-j,data,t['c'][l],t['d'][l],t['ld'][l],h[:R],noise[j])
                z,forecast=peer_only(teacher,j,h[:R],peer)
                true=teacher.obs(j,y[:R],mask[:R])[:,64:]
                if arm=='permuted':
                    z,forecast,conf=[x.roll(73,0) for x in (z,forecast,conf)]
            align=(distance(shared[:R],z)*conf[:,0]).mean()
            private_loss=(1-F.cosine_similarity(private[:R].float(),true.float())).mean()
            # Same distribution of teacher scores, with vs without correct query assignment.
            kd=(error(pred[:R],forecast,mask[:R])*conf[:,0]).mean()
            losses.append(torch.stack([sup,align,private_loss,kd]))
        parts=torch.stack(losses)
        return parts,(parts[:,0]+.05*parts[:,1]+.004*parts[:,2]+.12*parts[:,3]).sum()
    hist=[]
    score=np.inf
    def record(ep,lr,v):
        nonlocal best,score
        val=validation(net,data) if f<5 else None
        if val is not None:
            assert np.isfinite(val).all()
            err=np.dot(val,[.5,.26,.17,.035,.035])
            if err<score:best,score=ep,err
        hist.append(dict(epoch=ep,lr=lr,loss=v,val=val))
        if best==ep:save(dict(state=net.state_dict(),epoch=ep,signature=token),d/'model.pt')
    schedule=[.0008*(.2+.8*math.cos(math.pi*i/(2*TUNE))**2) for i in range(epochs)]
    optimize(net.student.parameters(),loss,schedule,lambda ep:batches(pools,B,static,noise,steps,ep),record)
    state=torch.load(d/'model.pt',weights_only=True,map_location='cuda')
    assert version()==token and state['epoch']==best
    net.load_state_dict(state['state'])
    if f<5:test(net,data,d)
    done=dict(arm=arm,fold=f,epoch=best,steps=steps,seed=SEED,signature=token,banks=data.info,
              parent=read(folder('joint',f)/'done.json')['signature'],elapsed=time.monotonic()-start)
    for name,values in [('history',hist),('pretrain',history0),('done',done)]:
        (d/f'{name}.json').write_text(json.dumps(values,indent=1))
    print('DONE',arm,f,best,flush=True)

def run():
    raw=Inputs()
    for f in range(6):
        if all((run_dir(f,a)/'done.json').exists() for a in NEW):
            assert all(read(run_dir(f,a)/'done.json')['signature']==version() for a in NEW)
            continue
        data=Fold(raw,f)
        torch.manual_seed(SEED)
        net=QueryModel().cuda()
        init={k:v.clone() for k,v in net.student.state_dict().items()}
        history=warmup(net,data)
        for arm in NEW:
            net.student.load_state_dict(init)
            tune(net,data,arm,history)
            gc.collect()
        del net,data
        gc.collect()
        torch.cuda.empty_cache()

if __name__=='__main__':
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    with torch.cuda.stream(torch.cuda.Stream()):run()
