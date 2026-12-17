"""One conditional network, two inference contracts, training-only response teacher."""
import torch
from torch import nn
import torch.nn.functional as F

def block(n,m,p=0.):
    return nn.Sequential(nn.Linear(n,m),nn.LayerNorm(m),nn.GELU(),nn.Dropout(p))

class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.r2=block(2048,64,.12)
        self.r4=block(1024,32,.12)
        self.desc=block(212,32,.12)
        self.cell=block(978,64,.1)
        self.dose=nn.Sequential(nn.Linear(2,16),nn.GELU())
        self.main=block(144,160,.12)
        self.context=block(208,160,.15)
        self.cell_gate=nn.Linear(208,160)
        self.trunk=block(160,160,.12)
        self.head=nn.ModuleList([block(160,128,.1),block(160,64)])
        self.output=nn.ModuleList([nn.Linear(128,978),nn.Linear(64,1)])

    def shared(self,cc,chem,dose):
        x=torch.cat([self.r2(chem[:,:2048]),self.r4(chem[:,2048:3072]),self.desc(chem[:,3072:]),self.dose(dose)],1)
        xc=torch.cat([x,self.cell(cc)],1)
        h=self.main(x)+torch.sigmoid(self.cell_gate(xc))*self.context(xc)
        return h+self.trunk(h)

    def forward(self,cc,chem,dose):
        h=self.shared(cc,chem,dose)
        return self.output[0](self.head[0](h)),self.output[1](self.head[1](h))

class Adaptive(nn.Module):
    """Fit the residual relative to a mixture of training-only empirical responses.
    No donors implies exact fallback to the pure student's prediction."""
    def __init__(self,hidden,width):
        super().__init__()
        self.gate=nn.Sequential(block(hidden+12+6,64),nn.Linear(64,5))
        self.code=nn.Sequential(nn.Linear(width if width>1 else 3,48),nn.Tanh())
        self.res=nn.Sequential(block(hidden+48+12,64),nn.Linear(64,width))
        nn.init.zeros_(self.res[-1].bias)
        nn.init.normal_(self.res[-1].weight,std=.001)
        self.expr=width>1

    def forward(self,h,y,meta,b0,b1,b2):
        pri=(b0,b1,b2)
        stats=torch.cat([z.square().mean(1,keepdim=True).add(1.e-6).sqrt() for z in pri]+
                        [(z*y.detach()).mean(1,keepdim=True) for z in pri],1)
        logits=self.gate(torch.cat([h,meta,stats],1)).float()
        ok=torch.cat([meta[:,1:2],meta[:,7:8],meta[:,10:11]],1)
        weights=torch.cat([logits[:,:3]-(1-ok)*1e4,logits[:,3:4]],1).softmax(1)
        prior=sum(weights[:,k:k+1]*p for k,p in enumerate(pri))
        z=self.code(prior if self.expr else torch.cat(pri,1))
        delta=self.res(torch.cat([h,z,meta],1))
        has=ok.amax(1,keepdim=True)
        adjust=prior+(weights[:,3:4]-1)*y*(2*logits[:,4:].sigmoid())+has*delta
        return y+adjust,weights

def mlp(n,m):
    return nn.Sequential(nn.Linear(n,64),nn.GELU(),nn.Linear(64,m))

class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.obs=nn.ModuleList([nn.Sequential(mlp(n,32),nn.LayerNorm(32)) for n in (978,1)])
        self.dec=nn.ModuleList([nn.Linear(32,n) for n in (978,1)])
        self.curve=nn.ModuleList([mlp(67,32) for _ in range(2)])
        for m in self.curve:
            nn.init.zeros_(m[-1].weight)
            nn.init.zeros_(m[-1].bias)
        self.cross=nn.ModuleList([mlp(32+128+2,32),mlp(32+2,32)])
        self.align=nn.ModuleList([mlp(n,32) for n in (128,64)])

    def interpolate(self,j,a,b,pos,fixed):
        t=pos[:,:1]
        if fixed: return a+t*(b-a)
        odds=(2*self.curve[j](torch.cat([a,b,pos],1)).float().tanh()).exp()
        w=t*odds/(1-t+t*odds)
        return a+w*(b-a)

    def loss(self,j,h,dose,target,other,other_pos,interior,own_pos,fixed):
        # target j at a real dose, estimate endpoint k at the same concentration.
        k=1-j
        z=self.obs[j](target)
        u,v=self.obs[k](other).chunk(2)
        peer=self.interpolate(k,u,v,other_pos,fixed)
        a,b=self.obs[j](interior[1]).chunk(2)
        hidden=self.interpolate(j,a,b,own_pos,fixed)
        recon=F.mse_loss(self.dec[j](z),target)+.4*F.mse_loss(self.dec[j](hidden),interior[0])
        reg=F.relu(.45-torch.sqrt(z.float().var(0)+1.e-4)).mean()
        ctx=[peer,dose]
        if j==0:ctx.append(h.detach())
        cross=self.cross[j](torch.cat(ctx,1))
        # Reduce influence of broad interpolation intervals. No extrapolation.
        weight=1/(1+other_pos[:,1].square())
        def distance(pred,ref):
            e=1-F.cosine_similarity(pred.float(),ref.detach().float(),dim=1)
            return (weight*e).mean()
        return .06*recon+.01*reg+.05*distance(cross,z)+.05*distance(self.align[j](h),peer)

class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.student=Student()
        self.adapt=nn.ModuleList([Adaptive(128,978),Adaptive(64,1)])
        self.teacher=Teacher()
