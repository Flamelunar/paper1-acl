"""Audited GRPO with either within-epoch or complete-epoch PMM curricula."""
from __future__ import annotations
import argparse
from collections import Counter
import gc
import json
import math
from pathlib import Path
import time

from evaluation.revision_prompts import transition_prompt
from evaluation.revision_schema import parse_transition, strict_json
from utils.chat import render_chat
from utils.artifacts import write_json, sha256_file
from utils.evaluation_io import append_jsonl

def budget_for(step,total,mode,budgets=(512,256,0),curriculum='within_epoch',epochs=1):
    if mode!='pmm':return 512
    if curriculum=='per_epoch':
        if epochs!=len(budgets) or total%epochs:
            raise ValueError('Each curriculum stage must cover one complete epoch')
        return budgets[min(epochs-1,step//(total//epochs))]
    return budgets[min(len(budgets)-1,len(budgets)*step//max(1,total))]

def format_reward(text,budget):
    """Partial credit depends only on generic JSON structure, never answer quality."""
    v=strict_json(text)
    if v is None:return 0.0
    score=0.25
    if isinstance(v.get('predicted_reply'),str) and v['predicted_reply'].strip():score+=0.25
    if budget:
        analysis=v.get('analysis')
        if isinstance(analysis,dict) and set(analysis)=={'belief','desire','concern'} and all(isinstance(x,str) and x.strip() for x in analysis.values()):score+=0.25
    elif 'analysis' not in v:score+=0.25
    if parse_transition(text,budget) is not None:score+=0.25
    return score

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['grpo_only','sft_grpo','pmm'],required=True)
    for name in ['init-model','train-file','output','merged-output']:p.add_argument('--'+name,required=True)
    p.add_argument('--generations',type=int,default=4);p.add_argument('--seed',type=int,default=20261010)
    p.add_argument('--epochs',type=int,default=1)
    p.add_argument('--expected-scenarios',type=int,default=256)
    p.add_argument('--analysis-budgets',type=int,nargs='+',default=[512,256,0])
    p.add_argument('--curriculum',choices=['within_epoch','per_epoch'],default='within_epoch')
    p.add_argument('--save-steps',type=int,default=32)
    p.add_argument('--resume',default=None);a=p.parse_args()
    if a.epochs<1 or a.expected_scenarios<1 or any(b<0 or b>512 for b in a.analysis_budgets):raise ValueError('Invalid training budget')
    if a.curriculum=='per_epoch' and (a.mode!='pmm' or a.epochs!=len(a.analysis_budgets)):raise ValueError('PMM per-epoch schedule requires one budget per epoch')
    import torch
    from datasets import Dataset
    from peft import get_peft_model
    from transformers import TrainerCallback
    from utils.trl_compat import load_grpo_components
    from utils.peft_compat import disable_bnb_when_unusable
    from utils.modeling import load_model,load_tokenizer,make_lora_config,seed_everything
    from utils.prediction_rewards import prediction_reward
    from merge_adapter import merge_adapter_model
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 CUDA required')
    disable_bnb_when_unusable();seed_everything(a.seed)
    root=Path(a.output)
    if root.exists() and any(root.iterdir()) and not a.resume:raise FileExistsError(root)
    root.mkdir(parents=True,exist_ok=True)
    rows=[json.loads(l) for l in Path(a.train_file).open() if l.strip()]
    if len(rows)!=2*a.expected_scenarios or len({r['group_id'] for r in rows})!=a.expected_scenarios:raise ValueError('RL contract requires two decisions per selected scene')
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('Duplicate RL decision IDs')
    if a.mode=='grpo_only':
        if Path(a.init_model).resolve()!=Path('/app/hzj/models/Qwen2.5-7B-Instruct').resolve():raise ValueError('GRPO-only must start from untouched Qwen')
    else:
        parent=json.loads((Path(a.init_model)/'training_contract.json').read_text())
        if parent['task']!='structured_wm' or parent['samples']!=4000:raise ValueError('Daily reply SFT required')
    tok=load_tokenizer(a.init_model,padding_side='left',add_strategy_tokens=False)
    model=load_model(a.init_model,precision='bf16')
    model=get_peft_model(model,make_lora_config(tok,rank=16,alpha=32,dropout=0.0,train_special_tokens=False))
    C,T=load_grpo_components();state={'step':0,'total':0};started=time.monotonic();exposures=Counter();stage_exposures={}
    if a.resume:
        resume_step=json.loads((Path(a.resume)/'trainer_state.json').read_text())['global_step']
        if not (root/'prompt_exposures.jsonl').exists():raise ValueError('Resume exposure evidence missing')
        saved_contract=json.loads((root/'training_contract.json').read_text())
        expected_total=len(rows)*a.generations*a.epochs//8
        if expected_total%a.epochs:raise ValueError('Nonintegral epoch boundary')
        for line in (root/'prompt_exposures.jsonl').read_text().splitlines():
            record=json.loads(line)
            if record['step']>=resume_step:continue
            exposures.update(record['ids'])
            stage=min(a.epochs-1,record['step']//(expected_total//a.epochs))
            stage_exposures.setdefault(stage,Counter()).update(record['ids'])
        # Keep the pre-resume log as evidence; the new log begins at the checkpoint.
        original=root/'prompt_exposures.jsonl'
        archive=root/f'prompt_exposures.before_resume_{time.time_ns()}.jsonl'
        original.rename(archive)
        with original.open('w',encoding='utf-8') as stream:
            for line in archive.read_text(encoding='utf-8').splitlines():
                if json.loads(line)['step']<resume_step:stream.write(line+'\n')
    def current_budget(step,total):return budget_for(step,total,a.mode,a.analysis_budgets,a.curriculum,a.epochs)
    def example(row,budget):
        return {**row,'prompt':render_chat(tok,transition_prompt(row['state'],row['history'],row['action'],budget)), 'analysis_budget':budget}
    ds=Dataset.from_list([example(row,a.analysis_budgets[0] if a.mode=='pmm' else 512) for row in rows])
    def reward_fn(completions,**kw):
        b=current_budget(state['step'],state['total']);values=[];details=[]
        if set(kw['analysis_budget'])!={b}:raise RuntimeError('Curriculum prompt/reward mismatch')
        for i,c in enumerate(completions):
            text=''.join(x['content'] for x in c) if isinstance(c,list) else str(c)
            row={k:v[i] for k,v in kw.items() if isinstance(v,(list,tuple)) and len(v)==len(completions)}
            f=format_reward(text,b)
            d={'format':f,'total':f}
            if a.mode=='pmm':
                d=prediction_reward(text,row,b,tok,format_weight=0.5)
            values.append(d['total']);details.append(d)
        append_jsonl(root/'reward_log.jsonl',{'step':state['step'],'analysis_budget':b,'components':details,
            'unique_completions':len(set(str(c) for c in completions)),'completion_count':len(completions)})
        return values
    class Trainer(T):
        def _tokenize_prompts(self,prompts):
            return self.processing_class(text=prompts,add_special_tokens=False)['input_ids'],None,{}
        def _generate_and_score_completions(self,inputs):
            state['step']=int(self.state.global_step);state['total']=int(self.state.max_steps)
            b=current_budget(state['step'],state['total'])
            # New generation length for analysis allowance; reply allowance stays fixed.
            length=b+192
            self.args.max_completion_length=length
            self.max_completion_length=length
            self.generation_config.max_new_tokens=length
            self.generation_config.do_sample=True
            self.generation_config.repetition_penalty=1.05
            exposures.update(x['id'] for x in inputs)
            stage=min(a.epochs-1,state['step']//(state['total']//a.epochs))
            stage_exposures.setdefault(stage,Counter()).update(x['id'] for x in inputs)
            append_jsonl(root/'prompt_exposures.jsonl',{'step':state['step'],'ids':[x['id'] for x in inputs],
                'analysis_budget':b,'max_completion_length':length,'epoch_index':stage})
            return super()._generate_and_score_completions([example(x,b) for x in inputs])
    class Audit(TrainerCallback):
        def on_step_end(self,args,s,control,**kw):
            append_jsonl(root/'steps.jsonl',{'step':s.global_step,'total':s.max_steps,'epoch':s.epoch,
                'seconds':time.monotonic()-started,'analysis_budget':current_budget(max(0,s.global_step-1),s.max_steps)})
            if a.curriculum=='per_epoch' and s.global_step%(s.max_steps//a.epochs)==0:control.should_save=True
            return control
    cfg=C(output_dir=str(root),num_train_epochs=a.epochs,max_steps=-1,per_device_train_batch_size=1,
        gradient_accumulation_steps=8,num_generations=a.generations,learning_rate=5e-6,
        temperature=1.0,top_p=0.92,max_completion_length=704,beta=0.04,epsilon=0.2,
        loss_type='dr_grpo',scale_rewards='group',mask_truncated_completions=False,
        bf16=True,fp16=False,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},
        warmup_ratio=0.05,max_grad_norm=0.3,save_steps=a.save_steps,save_total_limit=None,logging_steps=1,
        report_to='none',remove_unused_columns=False,dataloader_num_workers=0,seed=a.seed,data_seed=a.seed)
    contract={'task':'daily_pmm' if a.mode=='pmm' else 'daily_standard_grpo','mode':a.mode,
        'dataset':'DailyPersuasion','init_model':a.init_model,'init_mode':'base' if a.mode=='grpo_only' else 'sft',
        'epochs':a.epochs,'scenarios':a.expected_scenarios,'rows':len(rows),'num_generations':a.generations,'precision':'bf16',
        'reward':'reply_consistency+format+budget' if a.mode=='pmm' else 'generic_JSON_format_only',
        'KL_beta':0.04,'progressive_compression':a.mode=='pmm','analysis_budgets':a.analysis_budgets if a.mode=='pmm' else [512],
        'curriculum':a.curriculum,'output_analysis_budget':a.analysis_budgets[-1] if a.mode=='pmm' else 512,'reply_allowance':192,
        'optimism_reward':False,'train_file_sha256':sha256_file(a.train_file),'seed':a.seed,
        'epoch_note':'TRL repeats each prompt G times; global optimizer steps and actual prompt exposures audited in log'}
    if a.resume and saved_contract!=contract:raise ValueError('Resume training contract changed')
    write_json(root/'training_contract.json',contract)
    trainer=Trainer(model=model,args=cfg,reward_funcs=reward_fn,train_dataset=ds,processing_class=tok,callbacks=[Audit()])
    out=trainer.train(resume_from_checkpoint=a.resume)
    expected_ids={r['id'] for r in rows}
    if set(exposures)!=expected_ids or set(exposures.values())!={a.generations*a.epochs}:
        write_json(root/'epoch_coverage_failure.json',dict(exposures))
        raise RuntimeError('Actual generation exposures differ from requested complete epochs; refusing completed merge')
    if a.curriculum=='per_epoch':
        if set(stage_exposures)!=set(range(a.epochs)) or any(set(v)!=expected_ids or set(v.values())!={a.generations} for v in stage_exposures.values()):
            write_json(root/'epoch_coverage_failure.json',{str(k):dict(v) for k,v in stage_exposures.items()})
            raise RuntimeError('Each analysis budget must see every decision exactly G times')
    trainer.save_model(str(root));tok.save_pretrained(root)
    write_json(root/'trainer_metrics.json',{'global_step':trainer.state.global_step,'epoch':trainer.state.epoch,
        'wall_seconds':time.monotonic()-started,'log_history':trainer.state.log_history,'train_metrics':out.metrics,
        'unique_prompts_generated':len(exposures),'sampled_completions':sum(exposures.values()),'prompt_exposures':dict(exposures),
        'epoch_coverage':{str(k):{'unique_prompts':len(v),'sampled_completions':sum(v.values()),'counts':dict(v)} for k,v in stage_exposures.items()}})
    del trainer,model;gc.collect();torch.cuda.empty_cache()
    merge_adapter_model(a.init_model,str(root),a.merged_output,precision='bf16',add_strategy_tokens=False)

if __name__=='__main__':main()
