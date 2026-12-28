"""Aggregate only matched full test runs. Refuse to pool checkpoints or judges."""
from pathlib import Path
import csv,json,os,statistics,hashlib
index_hash=hashlib.sha256((Path(__file__).resolve().parent/"exp-plan/test-index.csv").read_bytes()).hexdigest()
base=Path(__file__).resolve().parent/'results/q35/eval'
batch=int(os.getenv('BATCH','1'))
rows=[]
for sender in ['Qwen2.5-7B-Instruct','Qwen3.5-9B','Olmo-3-7B-Instruct']:
    methods=['direct','cot','tomap','strategic','ma2p','sft','grpo']
    for ds,n in [('ctom',300),('daily',300),('inspired',99)]:
        for method in methods+['pmm']:
            runs=[]
            label=method+('-grpo' if method=='pmm' else '-sender')
            for seed in [101,202,303]:
                p=base/sender/ds/f'{label}-s{seed}-b3d3-n{n}-bs{batch}'
                meta=json.loads((p/'manifest.json').read_text())
                if meta["index"] != index_hash: raise ValueError(p)
                assert meta['args'].pop('seed')==seed
                if runs and meta!=previous:raise ValueError(p)
                previous=meta
                runs.append(json.loads((p/'summary.json').read_text()))
                if runs[-1]['n']!=n:raise ValueError(p)
            row=dict(sender=sender,dataset=ds,method=method)
            for metric in ['success','first','avg_turn']:
                values=[r[metric] for r in runs]
                row[metric]=f'{statistics.mean(values):.2f} ± {statistics.stdev(values):.2f}'
            rows.append(row)
with (base/'main.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
