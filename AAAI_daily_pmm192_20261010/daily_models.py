"""Resident batched local models, strict BF16 and explicit physical GPU allocation."""
from __future__ import annotations
import gc
import json
from pathlib import Path
import time

from utils.chat import render_chat

class BatchedSchemaProcessor:
    """Same LMFE allowed tokens, with one device-to-host copy per decode step."""
    def __init__(self,constraints,width,torch):
        import numpy as np
        self.constraints,self.width,self.torch,self.np=constraints,width,torch,np

    def __call__(self,input_ids,scores):
        if len(input_ids)!=len(self.constraints):raise ValueError('Schema processor requires one beam per prompt')
        generated=input_ids[:,self.width:].detach().cpu()
        allowed=self.np.zeros(tuple(scores.shape),dtype=self.np.bool_)
        for b,constraint in enumerate(self.constraints):
            ids=constraint(b,generated[b])
            if not ids:raise ValueError('JSON schema permits no next token')
            allowed[b,ids]=True
        device_allowed=self.torch.from_numpy(allowed).to(scores.device)
        mask=self.torch.full_like(scores,float('-inf'))
        mask.masked_fill_(device_allowed,0.0)
        return scores+mask

class BatchModel:
    def __init__(self,path,device,batch_size=8,schema_backend='hf_prefix'):
        import torch
        import transformers
        from transformers import AutoConfig,AutoTokenizer,AutoModelForCausalLM
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 GPU required')
        self.path,self.device,self.batch_size=str(path),device,batch_size
        if schema_backend not in ['hf_prefix','batched_prefix']:raise ValueError('Unknown schema backend')
        self.schema_backend=schema_backend
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=True,padding_side='left')
        if self.tokenizer.pad_token_id is None:self.tokenizer.pad_token=self.tokenizer.eos_token
        cfg=AutoConfig.from_pretrained(path,local_files_only=True,trust_remote_code=True)
        if cfg.model_type=='qwen3_5':
            # Preserve validated Qwen3.5 fast decode, avoiding variable-length prefill autotuning.
            from transformers.models.qwen3_5 import modeling_qwen3_5 as q
            q.FusedRMSNormGated=None;q.chunk_gated_delta_rule=None
            cls=transformers.Qwen3_5ForConditionalGeneration
        else:cls=AutoModelForCausalLM
        self.model=cls.from_pretrained(path,local_files_only=True,trust_remote_code=True,dtype=torch.bfloat16,attn_implementation='sdpa').to(device).eval()
        # Training disables caching; merged checkpoint configs retain that flag.
        # Restore KV caching only for inference, leaving training untouched.
        self.model.config.use_cache=True
        self.model.generation_config.use_cache=True
        if any(p.is_floating_point() and p.dtype!=torch.bfloat16 for p in self.model.parameters()):raise RuntimeError('Model precision differs from BF16')
        self.torch=torch;self.factory=None

    def unload(self):
        del self.model;gc.collect();self.torch.cuda.empty_cache()

    def generate(self,prompts,*,max_tokens=512,temperature=.95,top_p=.7,seed=42,schema=None):
        import copy
        import sys
        # Reuse paper2's installed schema enforcement dependency, without modifying that project.
        sys.path.insert(0,'/app/hzj/liujianjian/ljj-2-paper/my_eclp_final/our_ma2p_deps')
        from paper2_protocol.protocol import SchemaFactory
        if isinstance(schema,list) and len(schema)!=len(prompts):raise ValueError('Per-prompt schema count mismatch')
        results=[]
        for start in range(0,len(prompts),self.batch_size):
            batch=prompts[start:start+self.batch_size]
            rendered=[render_chat(self.tokenizer,p) for p in batch]
            # R1's native template may leave an open thinking tag. Public realization is uniform, no hidden chain-of-thought budget.
            if 'DeepSeek-R1' in self.path:
                rendered=[p+'\n</think>\n\n' if p.rstrip().endswith('<think>') else p for p in rendered]
            tokens=self.tokenizer(rendered,return_tensors='pt',padding=True,add_special_tokens=False)
            counts=tokens['attention_mask'].sum(dim=1).tolist();width=tokens['input_ids'].shape[1]
            if width+max_tokens>8192:raise ValueError('Full dialogue exceeds context; refusing silent truncation')
            tokens={k:v.to(self.device) for k,v in tokens.items()}
            generation=copy.deepcopy(self.model.generation_config)
            generation.use_cache=True
            generation.do_sample=temperature>0;generation.temperature=temperature if temperature>0 else None
            generation.top_p=top_p if temperature>0 else None;generation.top_k=50 if temperature>0 else None
            generation.pad_token_id=self.tokenizer.pad_token_id;generation.repetition_penalty=1.05
            kw={}
            original_getter=None;had_instance_getter=False
            if schema is not None:
                if self.factory is None:self.factory=SchemaFactory(self.tokenizer)
                schemas=schema[start:start+len(batch)] if isinstance(schema,list) else [schema]*len(batch)
                if self.schema_backend=='batched_prefix':
                    if generation.num_beams not in (None,1):raise ValueError('Batched schema decoding requires num_beams=1')
                    # Each callback receives exactly the generated suffix used by the original width slice.
                    constraints=[self.factory.constraint(s,0) for s in schemas]
                    legacy=[self.factory.constraint(s,width) for s in schemas]
                    kw['prefix_allowed_tokens_fn']=lambda b,x:legacy[b](b,x)
                    from transformers.generation.logits_process import PrefixConstrainedLogitsProcessor
                    replacement=BatchedSchemaProcessor(constraints,width,self.torch)
                    original_getter=self.model._get_logits_processor
                    had_instance_getter='_get_logits_processor' in self.model.__dict__
                    def same_position_processors(*args,**kwargs):
                        processors=original_getter(*args,**kwargs)
                        slots=[i for i,p in enumerate(processors) if isinstance(p,PrefixConstrainedLogitsProcessor)]
                        if len(slots)!=1:raise RuntimeError('Expected exactly one original schema processor')
                        processors[slots[0]]=replacement
                        return processors
                    # Preserve ordering relative to temperature/top-p, forced tokens and other processors.
                    self.model._get_logits_processor=same_position_processors
                else:
                    constraints=[self.factory.constraint(s,width) for s in schemas]
                    kw['prefix_allowed_tokens_fn']=lambda b,x:constraints[b](b,x)
            t=time.monotonic()
            print(json.dumps({'event':'inference_batch_start','model':Path(self.path).name,
                'prompts':len(batch),'input_width':width,'max_tokens':max_tokens,
                'use_cache':generation.use_cache,'precision':'bf16',
                'schema_backend':self.schema_backend if schema is not None else None,
                'memory_allocated_mib':self.torch.cuda.memory_allocated(self.device)//(1024**2),
                'memory_reserved_mib':self.torch.cuda.memory_reserved(self.device)//(1024**2)}),flush=True)
            try:
                with self.torch.random.fork_rng(devices=[self.torch.device(self.device).index]),self.torch.inference_mode():
                    self.torch.manual_seed(seed+start)
                    generated=self.model.generate(**tokens,generation_config=generation,max_new_tokens=max_tokens,**kw)
            finally:
                if original_getter is not None:
                    if had_instance_getter:self.model._get_logits_processor=original_getter
                    else:del self.model._get_logits_processor
            elapsed=time.monotonic()-t
            print(json.dumps({'event':'inference_batch_done','model':Path(self.path).name,
                'prompts':len(batch),'seconds':elapsed,'generated_width':generated.shape[1]-width,
                'memory_allocated_mib':self.torch.cuda.memory_allocated(self.device)//(1024**2),
                'memory_reserved_mib':self.torch.cuda.memory_reserved(self.device)//(1024**2),
                'device_peak_allocated_mib':self.torch.cuda.max_memory_allocated(self.device)//(1024**2)}),flush=True)
            eos=generation.eos_token_id
            eos={eos} if isinstance(eos,int) else set(eos or [self.tokenizer.eos_token_id])
            for j,out in enumerate(generated[:,width:].tolist()):
                n=next((i+1 for i,x in enumerate(out) if x in eos),len(out))
                raw=self.tokenizer.decode(out[:n],skip_special_tokens=True).strip()
                results.append({'raw_output':raw,'input_tokens':int(counts[j]),'output_tokens':n,
                    'seconds_per_batch':elapsed,'model':self.path,'precision':'bf16'})
            del tokens,generated
        return results
