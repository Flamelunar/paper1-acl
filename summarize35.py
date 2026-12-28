"""Aggregate only matched full test runs. Refuse to pool checkpoints or judges."""
from pathlib import Path
import csv,json,os,hashlib
index_hash=hashlib.sha256((Path(__file__).resolve().parent/"exp-plan/test-index.csv").read_bytes()).hexdigest()
base=Path(__file__).resolve().parent/'results/q35/eval'
batch=int(os.getenv('BATCH','1'))
rows=[]
for sender in ['Qwen2.5-7B-Instruct','Qwen3.5-9B','Olmo-3-7B-Instruct']:
    methods=['direct','cot','tomap','strategic','ma2p','sft','grpo']
    for ds,n in [('ctom',300),('daily',300)]:
        for method in methods+['pmm']:
            label=method+('-grpo' if method=='pmm' else '-sender')
            p=base/sender/ds/f'{label}-s101-b3d3-n{n}-bs{batch}'
            meta=json.loads((p/'manifest.json').read_text())
            args=meta['args']
            if meta['index']!=index_hash or (args['seed'],args['dataset'],args['method'],args['batch'])!=(101,ds,method,batch):
                raise ValueError(p)
            scores=json.loads((p/'summary.json').read_text())
            if scores['n']!=n or not (0<=scores['first']<=scores['success']<=100 and 1<=scores['avg_turn']<=4):
                raise ValueError(p)
            row=dict(sender=sender,dataset=ds,method=method,seed=101)
            for metric in ['success','first','avg_turn']:
                row[metric]=f'{scores[metric]:.2f}'
            rows.append(row)
assert len(rows)==48
with (base/'main.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
