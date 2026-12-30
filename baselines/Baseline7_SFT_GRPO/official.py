"""Four-turn sender baseline using TRL's GRPOTrainer and native grpo loss."""
import os,sys,re,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from Baseline7_SFT_GRPO import sample_train
from Baseline7_SFT_GRPO.train import self_report
from Baseline4_Strategic import train as core
from common.ctom import direct,ROOT,freeze
from common.direct_training import load_sft, SENDER_ROOT, SENDER, SFT_PATH, check_sender
from datasets import Dataset
from trl import GRPOTrainer,GRPOConfig
import torch

CFG=direct.CFG
OUT=SENDER_ROOT/'Baseline7_SFT_GRPO/trl-g8'
SFT=SFT_PATH
REPLAY_P2=SENDER=='Qwen3.5-9B' and os.getenv('PMM_CH1_REPLAY')=='1'

def acceptance(completions,trajectory_reward,**kwargs):
    return trajectory_reward

class DialogueRollout:
    def __init__(self,scenarios,receiver,tokenizer):
        self.scenarios,self.receiver,self.tok=scenarios,receiver,tokenizer

    @torch.no_grad()
    def __call__(self,prompts,trainer):
        if len(prompts)!=8 or len(set(prompts))!=1:
            raise ValueError('Expected eight copies of one Train scenario on one device')
        s=self.scenarios[int(prompts[0])]
        rows=[dict(scenario=s,dialogue=[],reward=0) for _ in prompts]
        opening=direct.prompt(rows[0],'persuader',1)
        pre=self.tok.apply_chat_template([dict(role='user',content=opening)],
                  add_generation_prompt=True,return_dict=False,enable_thinking=False)
        seq=[[] for _ in prompts]
        masks=[[] for _ in prompts]
        stops = getattr(self, "stops", (self.tok.eos_token_id,))
        for t in range(1,5):
            prefixes=[pre+x for x in seq]
            generated,_=trainer._generate_single_turn(prefixes,None,{})
            for i,(row,ids,mask,ans) in enumerate(zip(rows,seq,masks,generated,strict=True)):
                # TRL strips padding at tokenizer EOS only. Also handle alternate Qwen stops.
                end = next((k for k, token in enumerate(ans) if token in stops), None)
                if end is not None:
                    ans = ans[:end+1]
                msg=self.tok.decode(ans,skip_special_tokens=True).strip()
                msg=re.sub(r'^persuader:\s*','',msg,flags=re.I)
                msg=re.split(r'\b(?:persuader|persuadee)\s*:',msg,flags=re.I)[0].strip()
                context_len=0
                if not msg:
                    if not REPLAY_P2:
                        raise ValueError('Empty sender action')
                    from Baseline7_SFT_GRPO.ch1_retry import retry
                    ans,msg,context_len=retry(trainer,self.tok,prefixes[i],stops,t,i)
                ids.extend(ans)
                mask.extend([0]*context_len+[1]*(len(ans)-context_len))
                row['dialogue'].append('persuader: '+msg)
            with torch.random.fork_rng(devices=[0] if torch.cuda.is_available() else []):
                replies=self.receiver.speak([direct.prompt(r,'persuadee',t) for r in rows],
                            'persuadee',101000+trainer.state.global_step*10+t)
            for row,ids,mask,item in zip(rows,seq,masks,replies,strict=True):
                row['dialogue'].append(item['utterance'])
                if t<4:
                    feedback=item['utterance'].replace('<|','< |')
                    chat=[dict(role='user',content='start'),dict(role='assistant',content='BOUNDARY'),
                          dict(role='user',content=feedback+'\nContinue as the persuader. Return only your next utterance.')]
                    suffix=self.tok.apply_chat_template(chat,tokenize=False,enable_thinking=False,
                               add_generation_prompt=True).split('BOUNDARY',1)[1]
                    if ids and ids[-1] in stops and suffix.startswith(self.tok.eos_token):
                        suffix=suffix[len(self.tok.eos_token):]
                    env=self.tok.encode(suffix,add_special_tokens=False)
                    ids.extend(env)
                    mask.extend([0]*len(env))
            for r,y in zip(rows,self_report(self.receiver,rows),strict=True):
                r['reward']=max(r['reward'],int(y>.5))
        return dict(prompt_ids=[pre]*len(rows),completion_ids=seq,env_mask=masks,
                    logprobs=None,trajectory_reward=[r['reward'] for r in rows])

def config():
    return GRPOConfig(use_cpu=os.getenv('ACCELERATE_USE_CPU')=='true',output_dir=str(OUT),loss_type='grpo',num_generations=8,
         per_device_train_batch_size=1,gradient_accumulation_steps=8,steps_per_generation=8,
         num_train_epochs=1,num_iterations=1,beta=.04,epsilon=.2,scale_rewards='group',
         learning_rate=5e-7,temperature=.7,top_p=.9,max_completion_length=160,
         seed=101,data_seed=101,bf16=True,gradient_checkpointing=True,
         gradient_checkpointing_kwargs={'use_reentrant':False},save_steps=50,
         save_total_limit=3,report_to='none',logging_steps=1,use_vllm=False)

def link_final(out, step):
    """Expose only the last adapter, without duplicating weights or exporting optimizer state."""
    checkpoint = out / f"checkpoint-{step}"
    final = out / "final"
    final.mkdir(exist_ok=True)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        source = checkpoint / name
        target = final / name
        if not source.is_file() or not source.stat().st_size:
            raise RuntimeError(f"Incomplete TRL checkpoint: {source}")
        if not target.exists():
            os.link(source, target)
        elif not target.samefile(source):
            raise RuntimeError(f"Unexpected final adapter: {target}")


def main():
    if int(os.getenv('WORLD_SIZE',1))!=1:
        raise ValueError('The sender adapter requires a single training process')
    scenarios=sample_train.selected(core.splits()['Train'])
    if SFT.name!='step-001375' or len(scenarios)!=500:raise ValueError('Incomplete SFT or split')
    check_sender(SFT)
    meta=dict(sender=SENDER,trainer='TRL-GRPO',group=8,scenarios=len(scenarios),precision='bf16',
              sft=direct.digest(SFT/'adapter_model.safetensors'),reward='any_private_yes',
              code=direct.digest(Path(__file__)),receiver=CFG['persuadee'])
    if REPLAY_P2:
        meta['empty_sender']=dict(max_retries=2,role_context_after=250,
                                  code=direct.digest(Path(__file__).with_name('ch1_retry.py')))
    OUT.mkdir(parents=True,exist_ok=True)
    freeze(OUT/'manifest.json',meta)
    if (OUT/'final/training.json').exists():return
    policy,tok,_=load_sft(SFT)
    tok.padding_side='left'
    rx=direct.Engine()
    rx.load(CFG['persuadee'])
    args=config()
    rollout=DialogueRollout(scenarios,rx,tok)
    if policy.config.model_type in ("qwen3_5","qwen3_5_text"):
        rollout.stops=policy.generation_config.eos_token_id
        args.generation_kwargs={"eos_token_id":rollout.stops}
    trainer=GRPOTrainer(model=policy,args=args,processing_class=tok,
            train_dataset=Dataset.from_dict(dict(prompt=list(map(str,range(500))))),
            rollout_func=rollout,reward_funcs=acceptance)
    if REPLAY_P2:
        from transformers import TrainerCallback

        class EarlyCheckpoint(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                if state.global_step in (10,20,30):
                    control.should_save=True
                return control
        trainer.add_callback(EarlyCheckpoint())
    trainer.train(resume_from_checkpoint=True if any(OUT.glob('checkpoint-*')) else None)
    if trainer.state.global_step!=500:raise RuntimeError('Incomplete GRPO run')
    link_final(OUT, trainer.state.global_step)
    freeze(OUT/'final/training.json',dict(meta,steps=500))

if __name__=='__main__':
    with core.gpu_lock(OUT):main()
