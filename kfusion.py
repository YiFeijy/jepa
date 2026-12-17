"""Two response spaces. Training-only teachers access masked measurements."""
import torch
from torch import nn
from torch.nn import functional as F
from fusion import Student,Adaptive,mlp
from src.kconfig import K_FUNC

def masked_mse(pred,y,mask):
    err=torch.where(mask.bool(),pred.float()-y,0.)
    return err.square().sum()/mask.sum().clamp_min(1)

class FunctionalResidual(nn.Module):
    """Only the queried grid's dimensions have prior data in a given row."""
    def __init__(self):
        super().__init__()
        self.adapt=Adaptive(64+K_FUNC,K_FUNC)
    def forward(self,h,y,mask,meta,b0,b1,b2):
        hist,w=self.adapt(torch.cat([h,mask],1),y*mask,meta,b0*mask,b1*mask,b2*mask)
        return torch.where(mask.bool(),hist,y),w

class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.ModuleList([nn.Sequential(mlp(n,32),nn.LayerNorm(32)) for n in (978,2*K_FUNC)])
        self.dec=nn.ModuleList([nn.Linear(32,n) for n in (978,K_FUNC)])
        self.curve=nn.ModuleList([mlp(67,32) for _ in range(2)])
        for m in self.curve:
            nn.init.zeros_(m[-1].weight)
            nn.init.zeros_(m[-1].bias)
        self.cross=nn.ModuleList([mlp(32+128+2,32),mlp(32+2,32)])
        self.align=nn.ModuleList([mlp(n,32) for n in (128,64)])
        self.mix=mlp(3*32+3,32)
        self.hms_bias=nn.Parameter(torch.zeros(32))

    def encode(self,j,t,idx):
        obs=t['y'][idx]
        if j:
            mask=t['mask'][idx]
            obs=torch.cat([torch.where(mask.bool(),obs,0.),mask],-1)
        return self.enc[j](obs)

    def interp(self,j,t,idx,pos,fixed):
        u,v=self.encode(j,t,idx).unbind(-2)
        r=pos[...,:1]
        if not fixed:
            logits=self.curve[j](torch.cat([u,v,pos],-1)).float()
            odds=(2*logits.tanh()).exp()
            r=r*odds/(1-r+r*odds)
        return u+r*(v-u)

    def combine(self,grids,pos,available):
        reliability=available/(1+pos[...,1].square())
        values=grids*reliability.unsqueeze(-1)
        mean=values.sum(1)/reliability.sum(1,keepdim=True).clamp_min(1e-6)
        return mean+self.mix(torch.cat([values.flatten(1),reliability],1))

    @staticmethod
    def distance(pred,target,weight):
        return ((1-F.cosine_similarity(pred.float(),target.detach().float(),dim=1))*weight).mean()

    def direction(self,j,h,dose,peer,target,weight):
        ctx=[peer,dose]
        if j==0:ctx.append(h.detach())
        return (self.distance(self.cross[j](torch.cat(ctx,1)),target,weight)+
                self.distance(self.align[j](h),peer,weight))

    def forward(self,data,he,hf,queries,fixed,use_hms):
        z=data.z
        e,t=data.t
        x,r,oe,of,ph=queries
        eq=z['eq'][x]
        rev=z['frev'][r]
        fq=rev[:,0]
        grids=self.interp(1,t,z['knots'][x],z['pos'][x],fixed)
        peer_f=self.combine(grids,z['pos'][x],z['available'][x])
        peer_e=self.interp(0,e,rev[:,1:],z['frp'][r],fixed)
        we=(z['available'][x]/(1+z['pos'][x,:,1].square())).amax(1)
        wf=1/(1+z['frp'][r,1].square())
        ze=self.encode(0,e,eq)
        zf=self.encode(1,t,fq)
        cross=self.direction(0,he[:len(x)],e['dose'][eq],peer_f,ze,we)
        cross=cross+self.direction(1,hf[:len(r)],t['dose'][fq],peer_e,zf,wf)
        rec=F.mse_loss(self.dec[0](ze),e['y'][eq])
        rec=rec+masked_mse(self.dec[1](zf),t['y'][fq],t['mask'][fq])
        for j,tab,prefix,ii in [(0,e,'e',oe),(1,t,'f',of)]:
            ix=z[prefix+'own'][ii]
            hidden=self.interp(j,tab,ix[:,1:],z[prefix+'op'][ii],fixed)
            y=tab['y'][ix[:,0]]
            out=self.dec[j](hidden)
            rec=rec+.4*(masked_mse(out,y,tab['mask'][ix[:,0]]) if j else F.mse_loss(out,y))
        reg=sum(F.relu(.45-torch.sqrt(v.float().var(0)+1.e-4)).mean() for v in (ze,zf))
        if use_hms:
            # Direct HMS pairs have a platform-specific center, scale and latent shift.
            row=z['hms_rows'][ph]
            eh=z['hms_expr'][ph]
            a=self.enc[0](eh)+self.hms_bias
            b=self.encode(1,t,row)
            d=t['dose'][row]
            paired=self.direction(0,he[len(x):],d,b,a,1.)+self.direction(1,hf[len(r):],d,a,b,1.)
            cross=cross+.2*paired
            rec=rec+.2*(F.mse_loss(self.dec[0](a),eh)+masked_mse(self.dec[1](b),t['y'][row],t['mask'][row]))
        return .06*rec+.01*reg+.05*cross

class KFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.student=Student()
        self.student.output[1]=nn.Linear(64,K_FUNC)
        self.adapt=nn.ModuleList([Adaptive(128,978),FunctionalResidual()])
        self.teacher=Teacher()
