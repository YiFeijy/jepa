"""Fold-local bulk measurements. Sparse retrieval never indexes a held-out condition."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from bulk_split import C,K,ROOT
from bulk_report import folder,read
from kexport import Model
from src.kconfig import QUADRANTS
from bulk_joint import signature as parent_signature

OUT=ROOT/'out_query'
SEED=42
def gpu(a):return torch.as_tensor(a,device='cuda')

class Inputs:
    def __init__(self):
        x=dict(np.load(C/'features.npz'))
        old=dict(np.load(K/'common.npz'))
        self.lookup=pd.Index(x['drugs']).get_indexer(old['drugs'])
        assert self.lookup.min()>=0 and np.array_equal(old['mids'],x['cells'][:len(old['mids'])])
        self.groups=x['group']
        self.group=gpu(x['group'])
        self.chem=gpu(np.load(C/'chem.npy'))
        self.cc=gpu(x['cc'])
        self.rows=[dict(np.load(K/f'rows{j}.npz')) for j in range(2)]
        self.y=[np.load(K/f'y{j}.npy') for j in range(2)]
        self.extra=[]
        for name in ['extra_expression','ctrp_extra','secondary_extra','secondary_new_drugs']:
            with np.load(C/f'{name}.npz') as z:
                items={key:z[key] for key in ['c','d','dose','y']}
                if name=='extra_expression':
                    items['bits']=np.where(z['t']==24,z['bits'],0)
                else:items['bits']=np.load(C/f'{name}_bits.npy')
            self.extra.append(items)

def neighbors(feat,allowed):
    # Use only eligible entities as candidates. Input features need no response labels.
    norm=F.normalize(feat.float(),dim=1)
    b=norm[allowed].T.contiguous()
    return torch.cat([allowed[(x@b).topk(5,dim=1).indices] for x in norm.split(1024)])

class Bank:
    def __init__(self,c,d,dose,y,mask,data):
        self.c,self.d,self.ld,self.y,self.mask=c,d,dose,y,mask
        self.group=data.raw.group
        self.index=[]
        for ids,x in [(d,data.finger),(c,data.cell)]:
            order=torch.argsort(ids)
            count=torch.bincount(ids.long(),minlength=len(x))
            near=neighbors(x,torch.where(count>0)[0])
            self.index.append((order.int(),count.cumsum(0)-count,count,near))
        self.n=len(c)

    def candidates(self,c,d,noise):
        # Six samples on the most similar molecule, four on alternative structures,
        # two on the closest baseline and four on additional cells.
        out=[]
        for ids,(order,start,count,near),n,r in zip((d,c),self.index,(6,2),(noise[:,:10],noise[:,10:])):
            top=near[ids]
            keys=torch.cat((top[:,:1].expand(-1,n),top[:,1:]),1)
            slot=(r*count[keys]).long().minimum(count[keys]-1)
            out.append(order[start[keys]+slot].long())
        i=torch.cat(out,1)
        # Block the entire cell x chemical group, all doses and all assays.
        ok=(self.c[i]!=c[:,None])|(self.group[self.d[i]]!=self.group[d,None])
        return i,ok

def pack(data,j):
    row=data.tab[j]
    i=data.s[f'{j}_train']
    c,d,ld,y,m=[row[k][i] for k in ('c','d','ld','y','mask')]
    base_len=len(i)
    values=[(c,d,ld,y,m if j else None)]
    for dim,a in enumerate(data.raw.extra[1:] if j else data.raw.extra[:1]):
        ix=np.flatnonzero(a['bits']&(1<<data.f))
        x=gpu(a['y'][ix])
        mask=None
        if j:
            k=int(dim>0)
            mask=torch.zeros((len(ix),4),device='cuda')
            mask[:,k]=1.
            x=x*mask
        x=(x-data.mu[j])/data.sd[j]
        if j:x=x*mask
        values.append((gpu(a['c'][ix]),gpu(a['d'][ix]),gpu(a['dose'][ix]).log10(),x,mask))
    items=[torch.cat(t) if t[0] is not None else None for t in zip(*values)]
    b=Bank(*items,data)
    b.base_len=base_len
    return b

class Fold:
    @torch.no_grad()
    def __init__(self,raw,f):
        self.raw,self.f=raw,f
        self.s=dict(np.load(K/f'f{f}.npz'))
        base=Model([folder('joint',f)],parent_signature()).cuda().eval()
        self.base=base
        b=base.nets[0][0]
        self.mu=[getattr(b,f'{j}_mu') for j in range(2)]
        self.sd=[getattr(b,f'{j}_sd') for j in range(2)]
        self.cell=((raw.cc-b.cc_mean)/b.cc_sd).clamp(-5,5)
        self.finger=F.normalize(raw.chem[:,:2048],dim=1)
        chem=torch.cat([self.finger,F.normalize(raw.chem[:,2048:3072],dim=1),
                        ((raw.chem[:,3072:]-b.dense_mean)/b.dense_sd).clamp(-5,5)],1)
        trunk=b.student
        self.cm=trunk.cell(self.cell)
        self.dm=torch.cat([trunk.r2(chem[:,:2048]),trunk.r4(chem[:,2048:3072]),trunk.desc(chem[:,3072:])],1)
        self.tab=[]
        for j,r in enumerate(raw.rows):
            c=gpu(r['cell']).long()
            d=gpu(raw.lookup[r['drug']])
            ld=gpu(r['dose']).log10()
            y=gpu(raw.y[j]).clone()
            if f==5 and j:
                v=gpu(np.load(C/'corrected.npz')['y'])
                y[:len(v),0]=v
            mask=gpu(r['mask']).float()
            y=torch.where(mask.bool(),(y-self.mu[j])/self.sd[j],0.)
            table=dict(c=c,d=d,ld=ld,y=y,mask=mask)
            context=[]; preds=[]
            for idx in torch.arange(len(c),device='cuda').split(4096):
                t=(ld[idx]-b.dose_mean)/b.dose_sd
                args=self.cell[c[idx]],chem[d[idx]],torch.stack([t,t.square()],1)
                h=trunk.shared(*args)
                context.append(h)
                if j:
                    heads=base.nets[0]
                    pred=[]
                    for k in range(4):
                        net=heads[1+k].student
                        pred.append(net.output[1](net.head[1](net.shared(*args)))[:,k])
                    preds.append(torch.stack(pred,1))
                else:preds.append(trunk.output[0](trunk.head[0](h)))
            table.update(h=torch.cat(context),pred=torch.cat(preds))
            self.tab.append(table)
        self.bank=[pack(self,j) for j in range(2)]
        self.anchors=[]
        q,a=np.where(self.s['available']>0)
        self.anchors.append((gpu(self.s['eq'][q]),gpu(self.s['knots'][q,a]),gpu(self.s['pos'][q,a])))
        self.anchors.append((gpu(self.s['frev'][:,0]),gpu(self.s['frev'][:,1:]),gpu(self.s['frp'])))
        self.audit()

    def audit(self):
        info=[]
        forbid=[]
        if self.f<5:
            for j,r in enumerate(self.raw.rows):
                ix=np.concatenate([self.s[f'{j}_{k}'] for k in ('val',*QUADRANTS)])
                forbid.append(r['cell'][ix].astype('int64')*100000+r['group'][ix])
        for j,bank in enumerate(self.bank):
            assert torch.isfinite(bank.y).all()
            if forbid:
                keys=(bank.c.long()*100000+bank.group[bank.d]).cpu().numpy()
                assert not np.isin(keys,np.concatenate(forbid)).any()
            i,l,p=self.anchors[j]
            assert np.isin(i.cpu().numpy(),self.s[f'{j}_train']).all()
            assert np.isin(l.cpu().numpy(),self.s[f'{1-j}_train']).all()
            t=self.tab[j]
            q=torch.arange(2048,device='cuda')
            c,d=t['c'][q],t['d'][q]
            v,ok=bank.candidates(c,d,torch.rand(2048,16,device='cuda'))
            leak=(bank.c[v]==c[:,None])&(bank.group[bank.d[v]]==bank.group[d][:,None])
            assert not (leak&ok).any()
            info.append(dict(n=bank.n,anchor=len(i),valid_fraction=ok.float().mean().item(),holdout_hits=0))
        self.info=info
        print('banks',self.f,info,flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    raw=Inputs()
    data=Fold(raw,0)
    print('peak GiB',torch.cuda.max_memory_allocated()/2**30)
