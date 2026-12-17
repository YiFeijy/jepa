"""Store portable training logs separately so a fresh checkout never skips training."""
from query_train import ARMS,OUT,run_dir,read
from query_warm import NEW
import json
from pathlib import Path

def archive():
    records=[]
    for name in (*ARMS,*NEW,"sweep"):
        for f in range(6):
            d=run_dir(f,name)
            assert (d/'model.pt').is_file()
            record=read(d/'done.json')
            record['history']=read(d/'history.json')
            if name=='sweep':record['sweep']=read(d/'sweep.json')
            if name=='warm':record['teacher_pretrain']=read(d/'pretrain.json')
            if name=='permuted':
                assert read(d/'pretrain.json')==read(run_dir(f,'warm')/'pretrain.json')
                record['teacher_pretrain_shared_with']='warm'
            records.append(record)
    (OUT/'training.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in records))

if __name__=='__main__':archive()
