import argparse,json,sys,time,statistics
from pathlib import Path
root=Path('/app/hzj/liujianjian/ljj-1-paper/AAAIpersuasion-codedata');sys.path.insert(0,str(root))
p=argparse.ArgumentParser();p.add_argument('--label',required=True);a=p.parse_args()
import torch
from evaluation.runtime import LocalHFRunner
from evaluation.revision_schema import single_text
from transformers.models.qwen3_5 import modeling_qwen3_5 as module
module.chunk_gated_delta_rule = None
module.FusedRMSNormGated = None
base=Path('/app/hzj/liujianjian/ljj-1-paper/acceleration_validation')
requests=json.loads((base/'benchmark_prompts.json').read_text())
runner=LocalHFRunner('/app/hzj/models/Qwen3.5-9B','cuda:1','bf16',4096)
runner._load()
assert next(runner.model.parameters()).dtype==torch.bfloat16
print('LOADED',a.label,'fast_path',module.is_fast_path_available,flush=True)
# Compile/warm-up time is reported separately and excluded from steady-state timings.
warm_start=time.perf_counter()
runner.generate(requests[0]['prompt'],max_new_tokens=8,temperature=0,seed=123)
for q in requests[1:]:
    runner.generate(q['prompt'],max_new_tokens=8,temperature=0,seed=123)
torch.cuda.synchronize(1)
warm_seconds=time.perf_counter()-warm_start
print('WARMUP',a.label,warm_seconds,flush=True)
records=[]
for mode in ['greedy','sampled']:
 for i,q in enumerate(requests):
  temperature=0 if mode=='greedy' else q['temperature']
  torch.cuda.synchronize(1);start=time.perf_counter()
  text,tokens=runner.generate(q['prompt'],max_new_tokens=q['max_new_tokens'],temperature=temperature,top_p=q['top_p'],seed=q['seed'])
  torch.cuda.synchronize(1);seconds=time.perf_counter()-start
  records.append({'mode':mode,'prompt_index':i,'seconds':seconds,'tokens':tokens,'tokens_per_second':tokens/seconds,'valid':single_text(text,'persuader_utterance') is not None,'text':text})
  print(a.label,mode,i,round(seconds,3),tokens,'valid',records[-1]['valid'],flush=True)
result={'label':a.label,'model':runner.model_path,'precision':'bf16','fast_path':module.is_fast_path_available,'warmup_seconds':warm_seconds,'records':records,'mean_seconds':statistics.mean(r['seconds'] for r in records),'total_tokens':sum(r['tokens'] for r in records),'total_seconds':sum(r['seconds'] for r in records),'package_path':sys.path}
(base/(a.label+'_benchmark.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print('RESULT',a.label,result['mean_seconds'],flush=True)
