"""One Qwen backbone, trainable WM LoRA, frozen SFT reference for on-policy GRPO."""
import argparse, random, tempfile
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig
from peft import LoraConfig, PeftModel, get_peft_model
from corpus import MODEL, read, save, sha
from statistics import mean

TAIL_CAP=192
BETA=.04
CLIP=.2
PASSES=2
RANK=16

def load(stage,checkpoint,initial):
    q={} if stage=='sft' else dict(quantization_config=BitsAndBytesConfig(load_in_8bit=True))
    base=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,device_map={'':0},
                dtype=torch.bfloat16,attn_implementation='sdpa',**q)
    int8=sum(type(m).__name__=='Linear8bitLt' for m in base.modules())
    if (stage=='sft' and (int8 or base.dtype!=torch.bfloat16)) or (stage=='grpo' and not int8):
        raise RuntimeError('Unexpected precision')
    print('backbone',stage,base.dtype,'int8 linear layers',int8,flush=True)
    base.config.use_cache=False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    if checkpoint or initial:
        wm=PeftModel.from_pretrained(base,str(checkpoint or initial),is_trainable=True)
    else:
        wm=get_peft_model(base,LoraConfig(task_type='CAUSAL_LM',r=RANK,lora_alpha=2*RANK,
                          target_modules=['q_proj','v_proj'],lora_dropout=0.,bias='none'))
    if initial:
        wm.load_adapter(str(initial),'reference',is_trainable=False)
        wm.set_adapter('default')
    assert all('lora_' in n and '.default.' in n for n,p in wm.named_parameters() if p.requires_grad)
    return wm

def objective(now,old,ref,adv,cap):
    ratio=(now-old).clamp(-15,15).exp()
    delta=(ref-now).clamp(-15,15)
    kl=delta.exp()-delta-1
    # Dr.GRPO uses one common denominator across lengths (PMM Eq. 13).
    return (-torch.minimum(adv*ratio,adv*ratio.clamp(1-CLIP,1+CLIP))+BETA*kl).sum()/cap

def lr_at(lr,step,total):
    import math
    warmup=max(1,round(total*.05))
    if step<=warmup:
        return lr*step/warmup
    progress=(step-warmup)/max(1,total-warmup)
    return lr*(.1+.9*(1+math.cos(math.pi*progress))/2)

def update(model,opt):
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
    opt.step()

def checkpoint(out,step,model,opt,updates):
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        p=Path(tmp)/'adapter'
        model.save_pretrained(p,selected_adapters=['default'],safe_serialization=True)
        torch.save(dict(step=step,optimizer=opt.state_dict(),updates=updates),p/'optimizer.pt')
        p.rename(out/f'step-{step:06d}')

def finished(root,stage):
    meta=read(root/stage/'complete.json')
    path=root/stage/meta['adapter']
    assert meta['updates']>0 and sha(path/'adapter_model.safetensors')==meta['sha256']
    return path

def summarize(out, end, length):
    groups = [read(out/'metrics'/f'{s:06}.json') for s in range(end-length+1,end+1)]
    parts = [p for m in groups for p in m['components']]
    valid = [p for p in parts if p['valid']]
    report = dict(groups=len(groups), samples=len(parts), budget=groups[0]['budget'],
                  policy_groups=sum(m['policy_update'] for m in groups),
                  state_contrast=sum(m['state_contrast'] for m in groups),
                  pair_groups=sum(m['pair_update'] for m in groups),
                  updates=sum(m['updates'] for m in groups),
                  valid=len(valid), within=sum(p['within'] for p in parts),
                  exact=sum(p['state']==m['reference_state'] for m in groups for p in m['components']),
                  mean_tokens=mean(p['analysis_tokens'] for p in valid) if valid else None,
                  f1_diagnostic=mean(p['reply_f1'] for p in parts))
    save(out/f'stage-{end:06}.json', report)
    print(report, flush=True)
    if not report['state_contrast'] or not valid:
        raise RuntimeError('No valid state contrast. Inspect samples before proceeding.')
