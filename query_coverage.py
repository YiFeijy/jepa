"""Replay the exact cross-endpoint sampling schedule, separated by stage and fold."""
import torch
import numpy as np
import pandas as pd
import math
from query_warm import blank,rows,batches,PRE,R,B,version
from query_sweep import SIZE, fingerprint
from query_train import SEED, OUT,run_dir,read,Inputs,Fold,signature

def replay(data,stage):
    pools=rows(data)
    f=data.f
    arm='soft' if stage=='soft' else 'warm'
    done=read(run_dir(f,arm)/'done.json')
    assert done['signature']==(signature() if arm=='soft' else version())
    steps=done['steps']
    epochs=done['epoch']
    sizes=B
    if stage!='distill':
        pools+=[torch.arange(len(a[0]),device='cuda') for a in data.anchors]
        if stage=='teacher':
            steps=max(math.ceil(len(a[0])/R) for a in data.anchors)
            sizes=(R,96,64,32,R,R)
            epochs=PRE
        else:sizes=B+(R,R)
    ids=blank(sizes)
    shape={'distill':(2,R,16),'teacher':(2,R*2,16),'soft':(2,2,R*2,16)}
    noise=torch.empty(shape[stage],device='cuda')
    flags=[torch.zeros(len(t['c']),dtype=torch.int32,device='cuda') for t in data.tab]
    visits=[torch.zeros(b.n,dtype=torch.int32,device='cuda') for b in data.bank]
    totals=[0,0]
    for ep in range(1,epochs+1):
        for _ in batches(pools,sizes,ids,noise,steps,ep+(180 if stage=='teacher' else 0)):
            e,c,p,m=ids[:4]
            for j,i in enumerate([e[:R],torch.cat([c[:96],p[:64],m[:32]])]):
                if stage!='distill':i=torch.cat([data.anchors[j][0][ids[4+j]],i])
                t=data.tab[j]
                n=noise[j,1] if stage=='soft' else noise[j]
                idx,ok=data.bank[1-j].candidates(t['c'][i],t['d'][i],n)
                # Accumulate booleans without synchronizing every step.
                flags[j].scatter_reduce_(0,i,ok.any(1).int(),'amax')
                visits[1-j].scatter_reduce_(0,idx.flatten(),ok.flatten().int(),'amax')
                totals[j]+=len(i)
    records=[]
    for j,flag in enumerate(flags):
        anchors=torch.zeros_like(flag)
        anchors[data.anchors[j][0]]=True
        assert flag.sum() <= (len(pools[0]) if j==0 else sum(len(p) for p in pools[1:4]))
        b=data.bank[1-j]
        record=dict(fold=f,stage=stage,target=['expression','function'][j],draws=totals[j],
                    unique_queries=int(flag.sum()),queries_without_anchor=int((flag&~anchors).sum()),
                    donor_pool=b.n,unique_donors=int(visits[1-j].sum()),
                    extra_donors=int(visits[1-j][b.base_len:].sum()))
        records.append(record)
        if f==5:print(record,flush=True)
    return records

def sweep_replay(data):
    """Repeat the sweep RNG draws, counting allowed candidates before attention."""
    meta=read(run_dir(data.f,'sweep')/'sweep.json')
    assert meta['fingerprint']==fingerprint()
    for j,(source,batch) in enumerate(zip(data.bank,SIZE)):
        peer=data.bank[1-j]
        gen=torch.Generator(device='cuda').manual_seed(32000+SEED+j)
        order=torch.randperm(source.n,device='cuda',generator=gen)
        visited=torch.zeros(peer.n,dtype=torch.int32,device='cuda')
        noise=torch.empty(batch,16,device='cuda')
        counts=torch.zeros(5,dtype=torch.long,device='cuda')
        for row in order.split(batch):
            # The training tail draws noise for padding as well, then masks its loss.
            noise.uniform_(generator=gen)
            c,d=source.c[row],source.d[row]
            idx,ok=peer.candidates(c,d,noise[:len(row)])
            cell=peer.c[idx]==c[:,None]
            drug=peer.d[idx]==d[:,None]
            group=peer.group[peer.d[idx]]==peer.group[d,None]
            counts+=torch.stack([ok.any(1).sum(),(ok&cell).any(1).sum(),
                                (ok&drug).any(1).sum(),(ok&(cell|drug)).any(1).sum(),
                                (ok&cell&group).sum()])
            visited.scatter_reduce_(0,idx.flatten(),ok.int().flatten(),'amax')
        valid,same_cell,same_drug,either,leak=counts.tolist()
        assert leak==0 and valid==meta['coverage'][j]['with_neighbor']
        yield dict(fold=data.f,target=['expression','function'][j],queries=source.n,
                   with_neighbor=valid,same_cell=same_cell,same_structure=same_drug,
                   neither=valid-either,blocked_pair_hits=leak,donor_pool=peer.n,
                   unique_donors=int(visited.sum()),extra_donors=int(visited[peer.base_len:].sum()))

if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=True
    torch.set_num_threads(2)
    raw=Inputs()
    visits=[]
    stats=[]
    for f in range(6):
        data=Fold(raw,f)
        for phase in ('soft','teacher','distill'):stats.extend(replay(data,phase))
        visits.extend(sweep_replay(data))
        del data
    pd.DataFrame(visits).to_csv(OUT/'sweep_neighbors.csv',index=False)
    pd.DataFrame(stats).to_csv(OUT/'sampling.csv',index=False)
