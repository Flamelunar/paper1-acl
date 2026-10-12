#!/usr/bin/env python3
"""Run shared frozen BF16 models with validated Qwen3.5 inference kernels."""
import hashlib,importlib.metadata,json,os,sys
from pathlib import Path
PROJECT=Path('/app/hzj/liujianjian/ljj-1-paper/AAAIpersuasion-codedata')
sys.path.insert(0,str(PROJECT))
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen35
# Use native normalization: avoids repeated variable-length Triton autotuning.
qwen35.FusedRMSNormGated=None
qwen35.chunk_gated_delta_rule=None
from evaluation.runtime import LocalHFRunner
original_generate=LocalHFRunner.generate
implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
versions={name:importlib.metadata.version(name) for name in ['torch','transformers','flash-linear-attention','fla-core','causal-conv1d']}
def accelerated_generate(self,*args,**kwargs):
    text,tokens=original_generate(self,*args,**kwargs)
    kind=self.model.config.model_type
    self.last_usage['kernel_backend']='qwen35_fla_decode_conv_native_prefill_v1' if kind in {'qwen3_5','qwen3_5_text'} else 'hf_native_v1'
    self.last_usage['runtime_acceleration']={'implementation_sha256':implementation_sha256,'versions':versions,
        'precision':'bf16','triton_cache':os.environ.get('TRITON_CACHE_DIR'),
        'qwen35_prefill':'native_torch','qwen35_decode':'fla','qwen35_convolution':'local_sm80_cuda','qwen35_norm':'native_torch'}
    return text,tokens
LocalHFRunner.generate=accelerated_generate
from scripts.shared_fixed_service import main
if __name__=='__main__':main()
