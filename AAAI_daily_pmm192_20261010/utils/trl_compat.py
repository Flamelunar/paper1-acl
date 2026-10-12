"""Load TRL for BF16 LoRA training without its unused quantization backend.

TRL 1.5.1 imports its vLLM helper while importing GRPOTrainer. That helper
imports bitsandbytes whenever the package is installed, even for a run that
does not use vLLM or 4/8-bit weights. On the target host the installed
bitsandbytes/Triton binary needs glibc 2.34 while the OS has 2.31. Limit the
availability override to TRL import; this project uses neither backend.
"""
from __future__ import annotations

from unittest.mock import patch


def load_grpo_components():
    import transformers
    import transformers.utils as transformer_utils
    import transformers.utils.import_utils as import_utils

    # TRL's vLLM helper imports the function from different Transformers
    # namespaces across 1.5.x builds. Patch all aliases before the lazy import
    # resolves GRPOTrainer.
    with patch.object(transformers, "is_bitsandbytes_available", return_value=False), \
         patch.object(transformer_utils, "is_bitsandbytes_available", return_value=False), \
         patch.object(import_utils, "is_bitsandbytes_available", return_value=False):
        from trl import GRPOConfig, GRPOTrainer
    return GRPOConfig, GRPOTrainer
