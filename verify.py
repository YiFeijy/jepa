"""Final consistency checks and manifest for all training runs and portable models."""
import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from src.config import SEEDS,QUADRANTS
from predict import predict

root=Path(__file__).resolve().parent
out=root/'out'
models=root/'models'
summary=[]
for arm in ['fusion','masked','fixed','no_jepa']:
    for s in SEEDS if arm in ('masked','fusion') else [42]:
        chosen=[]
        for f in range(6 if arm in ('masked','fusion') else 5):
            path=out/f'{arm}_f{f}_s{s}'
            info=json.loads((path/'done.json').read_text())
            hist=json.loads((path/'history.json').read_text())
            steps=info['steps']
            assert info['seed']==s and info['arm']==arm and info['fold']==f
            assert np.isfinite([r['loss'] for r in hist]).all()
            assert all((path/f'best{j}.pt').stat().st_size>10000 for j in range(2))
            if f!=5:
                assert len(hist)==40
                v=np.array([r['val'] for r in hist])
                assert np.isfinite(v).all()
                pick=(v.mean(2).argmin(0)+1).tolist()
                assert pick==info['epochs']
                chosen.append(pick)
            else:
                assert info['epochs']==np.median(chosen,axis=0).tolist()
                assert len(hist)==max(info['epochs']) and all(r['val'] is None for r in hist)
            summary.append(dict(arm=arm,fold=f,seed=s,ep_e=info['epochs'][0],ep_v=info['epochs'][1],
                        steps=steps,epochs=len(hist),elapsed=info['elapsed']))
assert len(summary)==46
pd.DataFrame(summary).to_csv(out/'run_index.csv',index=False)
p=pd.read_csv(out/'scores.csv')
assert len(p)==320 and not p.duplicated(['arm','quadrant','path','seed','fold']).any()
for metric in ['e24_pcc','ctrp_mae','e24_mse','e24_hiq_pcc','ctrp_strong_mae']:
    assert np.isfinite(p[metric]).all()
g=pd.read_csv(out/'gates.csv')
assert len(g)==320 and g.query('quadrant=="both_unseen"').student.eq(1).all()
m=pd.read_csv(out/'summary.csv').set_index(['quadrant','model'])
assert len(m)==24
c=pd.read_csv(out/'contrasts.csv')
for control,a,b in [('masked_pure_minus_M1','masked_pure','M1_direct'),
                    ('masked_prior_minus_M4','masked_prior','M4_adaptive_res'),
                    ('masked_prior_minus_pure','masked_prior','masked_pure')]:
    for met in ['e24_pcc','ctrp_mae','strong_mae']:
        name='ctrp_strong_mae' if met=='strong_mae' else met
        for q in QUADRANTS:
            d=c[(c.quadrant==q)&(c.metric==met)&(c.contrast==control)].delta.item()
            assert abs(d-(m.loc[(q,a),name]-m.loc[(q,b),name]))<1e-6
z=np.load(models/'example.npz')
for prefix in ('masked_',''):
    file=models/f'{prefix}pure.ts'
    args=[z[k] for k in ('ccle','chem','dose_uM')]
    y=predict(*args,model=file)
    example=np.load(models/f'{prefix}example_output.npz')
    for j,key in enumerate(['expression24','ctrp_pv72']):
        np.testing.assert_allclose(y[j],example[key],rtol=.0001,atol=1e-5)
    single=predict(*[v[:1] for v in args],model=file)
    for a,b in zip(y,single):
        np.testing.assert_allclose(a[:1],b,atol=2e-5,rtol=2e-5)
files=[x for x in models.glob('*') if x.is_file() and not x.name.startswith('check_')]
with (out/'model_sha256.txt').open('w') as fh:
    for x in sorted(files):
        fh.write(hashlib.sha256(x.read_bytes()).hexdigest()+'  '+str(x.relative_to(root))+'\n')
print('Verified 40 cross-validation fits + 6 all-data refits, selection, paired deltas, exports and batch independence.')
