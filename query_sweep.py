"""Let every eligible measurement query the opposite bank. Update retrieval weights only."""
import hashlib,json,math,time,gc
import torch
import numpy as np
from query_warm import version,peer_only,tune,QueryModel,error,distance,tokens
from query_train import ROOT,OUT,SEED,Fold,Inputs,run_dir,read,optimize

SIZE=(512,4096)

def fingerprint():
    return hashlib.sha256(version().encode()+(ROOT/'query_sweep.py').read_bytes()).hexdigest()

def query_context(data,c,d,ld):
    b=data.base.nets[0][0]
    s=b.student
    u=(ld-b.dose_mean)/b.dose_sd
    x=torch.cat([data.dm[d],s.dose(torch.stack([u,u.square()],1))],1)
    xc=torch.cat([x,data.cm[c]],1)
    h=s.main(x)+torch.sigmoid(s.cell_gate(xc))*s.context(xc)
    return h+s.trunk(h)

def sweep(net,data,j):
    t=net.teacher
    b=data.bank[j]
    peer=data.bank[1-j]
    n=SIZE[j]
    steps=math.ceil(b.n/n)
    gen=torch.Generator(device='cuda').manual_seed(32000+SEED+j)
    ix=torch.randperm(b.n,device='cuda',generator=gen)
    assert torch.bincount(ix,minlength=b.n).eq(1).all()
    pad=n*steps-b.n
    ix=torch.cat((ix,ix[:pad])).view(steps,n)
    q=torch.empty(n,dtype=torch.long,device='cuda')
    noise=torch.empty(n,16,device='cuda')
    valid=torch.ones(n,device='cuda')
    den=valid.sum()
    params=[]
    for layer in (t.query,t.key,t.importance,t.gate):
        params.extend(layer[1-j].parameters())
    net.requires_grad_(False)
    for p in params:p.requires_grad_(True)
    def loss():
        c,d,ld=b.c[q],b.d[q],b.ld[q]
        y=b.y[q]
        m=b.mask[q] if j else torch.ones_like(y[:,:1])
        h=query_context(data,c,d,ld)
        retrieved,conf=t.retrieve(1-j,data,c,d,ld,h,noise)
        z,pred=peer_only(t,j,h,retrieved)
        target=tokens(t.obs(j,y,m))
        err=error(pred,y,m)
        align=distance(z,target)
        ok=(conf[:,0]>0).float()*valid
        parts=torch.stack([(ok*err).sum(),(ok*align).sum(),ok.sum(),(valid*conf[:,0]).sum()])/den
        return parts,parts[0]+.1*parts[1]
    def order(ep):
        for step in range(steps):
            q.copy_(ix[step])
            noise.uniform_(generator=gen)
            if step==steps-1 and pad:valid[-pad:].zero_()
            yield step
    result={}
    def record(ep,lr,losses):
        got=round(losses[2]*steps*n)
        assert 0<=got<=b.n+1
        result.update(target=j,queries=b.n,with_neighbor=min(got,b.n),steps=steps,padding=pad,
                      mse_sum_over_slots=losses[0],alignment=losses[1],mean_gate=losses[3])
        print('sweep',data.f,result,flush=True)
    optimize(params,loss,[.00010],order,record)
    return result

def fit(data):
    token=fingerprint()
    f=data.f
    path=run_dir(f,'sweep')
    if (path/'sweep.json').exists():
        assert read(path/'sweep.json')['fingerprint']==token
        return
    if f==5:
        assert all(read(run_dir(i,'sweep')/'sweep.json')['fingerprint']==token for i in range(5))
    start=time.monotonic()
    torch.manual_seed(SEED)
    net=QueryModel().cuda()
    checkpoint=torch.load(run_dir(f,'warm')/'model.pt',map_location='cuda',weights_only=True)
    assert checkpoint['signature']==version()
    # Carry over only the fixed-eight-epoch teacher. No selected student weights.
    net.teacher.load_state_dict({k[8:]:v for k,v in checkpoint['state'].items() if k.startswith('teacher.')})
    net.teacher.eval()
    data.base.requires_grad_(False)
    for j,t in enumerate(data.tab):
        ids=torch.arange(512,device='cuda')
        h=query_context(data,t['c'][ids],t['d'][ids],t['ld'][ids])
        torch.testing.assert_close(h,t['h'][ids],rtol=.004,atol=.004)
    hist=[sweep(net,data,j) for j in (0,1)]
    net.teacher.requires_grad_(False)
    net.student.requires_grad_(True)
    tune(net,data,'sweep',hist)
    assert token==fingerprint()
    (path/'sweep.json').write_text(json.dumps(dict(fingerprint=token,elapsed=time.monotonic()-start,coverage=hist),indent=2))

if __name__=='__main__':
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    with torch.cuda.stream(torch.cuda.Stream()):
        raw=Inputs()
        for f in range(6):
            data=Fold(raw,f)
            fit(data)
            del data
            gc.collect()
            torch.cuda.empty_cache()
