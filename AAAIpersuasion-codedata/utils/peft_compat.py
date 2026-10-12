"""Disable an unusable optional bitsandbytes backend on the target host."""
from __future__ import annotations


def disable_bnb_when_unusable() -> None:
    """Make PEFT choose native LoRA layers for full precision/BF16 models.

    The target environment contains bitsandbytes 0.49.2, but importing its
    Triton kernels fails under glibc 2.31. All project training loads normal
    BF16/FP16 checkpoints and never requests a quantized PEFT layer, so this
    optional dispatcher is unnecessary. PEFT caches the availability helpers
    in imported modules; patch every loaded copy before ``get_peft_model``.
    """
    import peft.import_utils as import_utils

    import_utils.is_bnb_available = lambda: False
    import_utils.is_bnb_4bit_available = lambda: False
    for module_name in ("peft.tuners.lora.model", "peft.tuners.lora.layer"):
        module = __import__(module_name, fromlist=["*"])
        if hasattr(module, "is_bnb_available"):
            module.is_bnb_available = lambda: False
        if hasattr(module, "is_bnb_4bit_available"):
            module.is_bnb_4bit_available = lambda: False
