"""Diagnostic only. Lock both sides out of training, then reveal at most the peer response."""
from collections import defaultdict
import torch
import numpy as np
import pandas as pd
from query_train import run_dir,signature
from query_model import QueryModel,tokens
from query_warm import version,peer_only
from query_bank import OUT,Inputs,Fold,QUADRANTS,gpu,SEED
from kreport import contrast,KFUNC_NAMES

def exact(data):
    sides=[]
    for j,r in enumerate(data.raw.rows):
        side=[]
        for q in QUADRANTS:
            ix=data.s[f'{j}_{q}']
            frame=pd.DataFrame({k:r[k][ix] for k in ('cell','drug','dose','group')})
            frame['q']=q
            frame[f'i{j}']=ix
            if j:frame['a']=r['assay'][ix]
            side.append(frame)
        sides.append(pd.concat(side,ignore_index=True))
    both=sides[0].merge(sides[1],on=['cell','drug','dose','group','q'])
    assert len(both)>0
    for j in range(2):
        assert not np.isin(both[f'i{j}'],data.s[f'{j}_train']).any()
    return both

def shuffled(both):
    # Permute measured peers without changing assay. Do not let rows map to themselves.
    rng=np.random.default_rng(774)
    dest=np.empty(len(both),int)
    for _,table in both.groupby('a'):
        ix=table.sort_values('group').index.to_numpy()
        n=len(ix)
        assert n>=2
        dest[ix]=np.roll(ix,n//2)
    assert (dest!=np.arange(len(dest))).all()
    return gpu(dest)

@torch.no_grad()
def run(arm):
    prefix="hidden" if arm=="soft" else arm+"_hidden"
    raw=Inputs()
    parts=defaultdict(list)
    records=[]
    covered=[]
    for f in range(5):
        torch.manual_seed(SEED+f)
        data=Fold(raw,f)
        state=torch.load(run_dir(f,arm)/'model.pt',map_location='cuda',weights_only=True)
        assert state['signature']==(signature() if arm=='soft' else version())
        if arm=='sweep':
            from query_sweep import fingerprint
            from query_train import read
            assert read(run_dir(f,arm)/'sweep.json')['fingerprint']==fingerprint()
        net=QueryModel().cuda().eval()
        net.load_state_dict(state['state'])
        teacher=net.teacher
        both=exact(data)
        swap=shuffled(both)
        for (q,a),g in both.groupby(['q','a']):
            covered.append([f,q,a,len(g),g.i0.nunique(),g.group.nunique()])
        for j in (0,1):
            t,u=data.tab[j],data.tab[1-j]
            i=gpu(both[f'i{j}'].to_numpy())
            other=gpu(both[f'i{1-j}'].to_numpy())
            y,m=u['y'][other],u['mask'][other]
            true=tokens(teacher.obs(1-j,y,m))
            h,c,d,ld=[t[k][i] for k in ('h','c','d','ld')]
            assert torch.equal(c,u['c'][other]) and torch.equal(d,u['d'][other]) and torch.equal(ld,u['ld'][other])
            noise=[torch.rand(len(i),16,device='cuda') for _ in range(2)]
            own,peer=[teacher.retrieve(k,data,c,d,ld,h,n)[0] for k,n in zip((j,1-j),noise)]
            # Preserve keys, attention and platform masks. Break only response-content identity.
            bank=data.bank[1-j]
            gen=torch.Generator(device='cuda').manual_seed(891+f)
            perm=torch.arange(bank.n,device='cuda')
            channels=[perm.clone()] if j else [torch.where(bank.mask[:,k]>0)[0] for k in range(3)]
            for ids in channels:
                perm[ids]=ids[torch.randperm(len(ids),device='cuda',generator=gen)]
            if not j:assert torch.equal(bank.mask[perm],bank.mask)
            before=bank.y
            try:
                bank.y=before[perm]
                wrong=teacher.retrieve(1-j,data,c,d,ld,h,noise[1])[0]
            finally:bank.y=before
            zero=torch.zeros_like(peer)
            modes={'random_values':wrong,'retrieved':peer,'peer_off':zero,'peer_shuffled':peer[swap],'revealed':true,'wrong_measurement':true[swap]}
            if arm=='soft':
                preds={k:teacher.cross(j,h,own,v)[1] for k,v in modes.items()}
                preds['context']=teacher.cross(j,h,zero,zero)[1]
            else:
                preds={k:peer_only(teacher,j,h,v)[1] for k,v in modes.items()}
            preds['student']=net.student(j,h,t['pred'][i])[0]
            truth=t['y'][i]*data.sd[j]+data.mu[j]
            for dim in (range(4) if j else [-1]):
                ix=t['mask'][i,dim].bool()
                group=both.group.to_numpy()[ix.cpu().numpy()]
                if not len(group):continue
                metric=KFUNC_NAMES[dim]+'_mae' if j else 'expression24_pcc'
                results={}
                for name,p in preds.items():
                    v=p*data.sd[j]+data.mu[j]
                    if j:value=(v[ix,dim]-truth[ix,dim]).abs()
                    else:value=torch.nn.functional.cosine_similarity(v-v.mean(1,True),truth-truth.mean(1,True))
                    assert torch.isfinite(value).all()
                    results[name]=value.cpu().numpy().astype('d')
                    records.append((f,metric,name,len(value),value.mean().item()))
                diff=pd.DataFrame({a+'_minus_'+b:results[a]-results[b] for a,b in [
                  ('retrieved','peer_off'),('retrieved','random_values'),('retrieved','peer_shuffled'),
                  ('revealed','wrong_measurement'),('revealed','retrieved')]})
                diff['weight']=1.
                parts['test_exact',metric].append(diff.groupby(group).sum().rename_axis('group')/len(group))
        del data
    df=pd.DataFrame(records,columns=['fold','metric','path','n','score'])
    summary=df.groupby(['metric','path']).score.mean().unstack()
    print(summary.round(5).to_string())
    df.to_csv(OUT/f'{prefix}_folds.csv',index=False)
    summary.to_csv(OUT/f'{prefix}.csv')
    pd.DataFrame(covered,columns=['fold','quadrant','assay','links','expression_rows','groups']).to_csv(OUT/f'{prefix}_counts.csv',index=False)
    contrast(parts).to_csv(OUT/f'{prefix}_ci.csv',index=False)

if __name__=='__main__':
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    import sys
    for arm in (sys.argv[1:] or ["soft","warm","sweep"]):
        assert arm in ("soft","warm","sweep")
        run(arm)
