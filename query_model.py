"""Pre-dose student and two training-only token teachers."""
import math
import torch
from torch import nn
from torch.nn import functional as F

N=4
D=16
W=N*D
PRIVATE=32
WIDTH=(978,4)
def mlp(a,b,h=96):
    return nn.Sequential(nn.Linear(a,h),nn.LayerNorm(h),nn.GELU(),nn.Linear(h,b))

def distance(x,y):
    return (1-F.cosine_similarity(x.float(),y.detach().float(),dim=-1)).mean((1,))

def error(p,y,m):
    return (((p.float()-y)**2)*m).sum(1)/m.expand_as(y).sum(1).clamp_min(1.)

def tokens(x):
    return x[...,:W].unflatten(-1,(N,D))

class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.common=mlp(160,W)
        self.private=nn.ModuleList([mlp(160,PRIVATE,64) for _ in WIDTH])
        self.decode=nn.ModuleList([nn.Linear(W+PRIVATE,n) for n in WIDTH])
        for layer in self.decode:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self,j,h,pred):
        code=self.common(h)
        own=self.private[j](h)
        delta=self.decode[j](torch.cat([code,own],1)).float()
        return pred+.2*delta,tokens(code),own

class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=nn.ModuleList([mlp(978,W+PRIVATE,128),mlp(8,W+PRIVATE,64)])
        self.decode=nn.ModuleList([nn.Linear(W+PRIVATE,n) for n in WIDTH])
        self.key=nn.ModuleList([nn.Linear(194,W) for _ in WIDTH])
        self.query=nn.ModuleList([mlp(160,W) for _ in WIDTH])
        self.importance=nn.ModuleList([mlp(5,N,24) for _ in WIDTH])
        self.gate=nn.ModuleList([mlp(6,1,16) for _ in WIDTH])
        self.curve=nn.ModuleList([mlp(2*D+3,D,32) for _ in WIDTH])
        self.bridge=nn.ModuleList([nn.Linear(D,D) for _ in WIDTH])
        self.context=nn.ModuleList([mlp(160,W) for _ in WIDTH])
        self.mix=nn.ModuleList([mlp(3*W,W) for _ in WIDTH])
        self.head=nn.ModuleList([nn.Linear(W,n) for n in WIDTH])
        for curve in self.curve:
            nn.init.zeros_(curve[-1].weight)
            nn.init.zeros_(curve[-1].bias)

    def obs(self,j,y,m):
        return self.encode[j](torch.cat([y*m,m],-1) if j else y)

    def interpolate(self,j,y,m,pos):
        a,b=tokens(self.obs(j,y,m)).unbind(1)
        p=pos[:,None,:].expand(-1,N,-1)
        u=p[:,:,:1]
        odds=(2*self.curve[j](torch.cat([a,b,p],2)).float().tanh()).exp()
        return a+u*odds/(1-u+u*odds)*(b-a)

    def retrieve(self,j,data,c,d,ld,h,noise):
        bank=data.bank[j]
        i,valid=bank.candidates(c,d,noise)
        bc,bd,z=bank.c[i],bank.d[i],bank.ld[i]
        v=tokens(self.obs(j,bank.y[i],bank.mask[i] if j else None))
        gap=z-ld[:,None]
        x=torch.cat([data.cm[bc],data.dm[bd],z.unsqueeze(2),gap.unsqueeze(2)],2)
        k=tokens(self.key[j](x))
        q=tokens(self.query[j](h)).unsqueeze(1)
        cs=F.cosine_similarity(data.cm[bc],data.cm[c,None],dim=2)
        ds=F.cosine_similarity(data.dm[bd],data.dm[d,None],dim=2)
        feat=torch.stack([cs,ds,gap.abs(),(bc==c[:,None]).float(),(bd==d[:,None]).float()],2)
        score=(q*k).float().sum(-1)/math.sqrt(D)+self.importance[j](feat)
        score=score+(cs+ds+1.5*feat[:,:,4]-gap.abs()).unsqueeze(2)
        mask=valid.unsqueeze(-1)
        w=score.masked_fill(~mask,-1e4).softmax(1)*mask
        value=(w.unsqueeze(-1)*v).sum(1)
        stats=torch.cat([(w.mean(2,keepdim=True)*feat).sum(1),w.square().sum(1).mean(1,keepdim=True)],1)
        conf=self.gate[j](stats).float().sigmoid()*valid.any(1,keepdim=True)
        return value*conf.unsqueeze(2),conf

    def cross(self,j,h,own,peer):
        context=tokens(self.context[j](h))
        attn=(context@peer.transpose(1,2)/math.sqrt(D)).softmax(-1)
        other=self.bridge[j](attn@peer)
        forecast=self.mix[j](torch.cat([context,own,other],2).flatten(1))
        return tokens(forecast),self.head[j](forecast).float()

class QueryModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.student=Student()
        self.teacher=Teacher()
        self.register_buffer("weights",torch.tensor([.52,.34,.07,.07]))

    def loss(self,j,data,indices,ai,noise,memory):
        t=data.tab[j]
        y,m=t['y'][indices],t['mask'][indices]
        pred,shared,private=self.student(j,t['h'][indices],t['pred'][indices])
        supervised=error(pred,y,m)
        if j:
            weights=self.weights
            supervised=(((pred-y)**2*m).sum(0)/m.sum(0).clamp_min(1)*weights).sum()
        else:supervised=supervised.mean()
        teacher=self.teacher
        ar,knots,pos=data.anchors[j]
        n=len(ai)
        ix=torch.cat([ar[ai],indices[:n]])
        h,c,d,ld,answer,mask=[t[name][ix] for name in ('h','c','d','ld','y','mask')]
        base=t['pred'][ix]
        if memory:
            own,ca=teacher.retrieve(j,data,c,d,ld,h,noise[0])
            peer,cb=teacher.retrieve(1-j,data,c,d,ld,h,noise[1])
            strength=.5*(ca+cb)
        else:
            own=peer=h.new_zeros((len(ix),N,D))
            strength=h.new_zeros((len(ix),1))
        other=data.tab[1-j]
        l=knots[ai]
        p=pos[ai]
        observed=teacher.interpolate(1-j,other['y'][l],other['mask'][l],p)
        reliability=1/(1+p[:,1:2].square())
        # Paired anchors teach both the masked (memory only) and measured-peer paths.
        z,predicted=teacher.cross(j,h,own,peer)
        za,anchored=teacher.cross(j,h[:n],own[:n],observed*reliability.unsqueeze(2))
        full=teacher.obs(j,answer,mask)
        target=tokens(full)
        recon=teacher.decode[j](full)
        shared_target=teacher.head[j](full[:,:W])
        orth=F.normalize(full[:,:W].float()-full[:,:W].float().mean(0),dim=0).T @ F.normalize(
            full[:,W:].float()-full[:,W:].float().mean(0),dim=0)
        rec=error(recon,answer,mask).mean()+.3*error(shared_target,answer,mask).mean()+.05*orth.square().mean()
        soft=error(predicted,answer,mask).mean()+.15*distance(z,target).mean()
        hard=((error(anchored,answer[:n],mask[:n])+.15*distance(za,target[:n]))*reliability[:,0]).mean()
        # Teacher receives labels. Only detached tokens and confidence guide the student.
        st,ss,pr=self.student(j,h,base)
        distill=((.25+strength[:,0].detach())*distance(ss,z)).mean()
        distill=distill+.25*(distance(ss[:n],za)*reliability[:,0]).mean()
        distill=distill+.12*(1-F.cosine_similarity(pr.float(),full[:,W:].detach().float())).mean()
        return torch.stack([supervised,rec,soft,hard,distill,strength.detach().mean()])

def objective(parts):
    return (parts[:,0]+.12*parts[:,1]+.18*parts[:,2]+.12*parts[:,3]+.025*parts[:,4]).sum()
