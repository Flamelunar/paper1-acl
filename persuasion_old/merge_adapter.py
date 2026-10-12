from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from peft import PeftModel

from persuasion_imad.modeling import load_causal_model, load_tokenizer, model_family


def build_merge_save_kwargs(family: str, precision: str) -> dict[str, object]:
    kwargs: dict[str, object] = {
        "safe_serialization": True,
        "max_shard_size": "2GB",
    }
    if family == "ministral3" and precision in {"bf16", "fp16", "fp32"}:
        # This flag is intentionally Ministral3-only. Other model families
        # retain Transformers' default serialization behavior.
        kwargs["save_original_format"] = False
    return kwargs


def validate_ministral3_dense_output(output_path: Path) -> None:
    """Ensure a Ministral3 merge cannot silently become an FP8/dense hybrid."""
    from safetensors import safe_open

    invalid_tensors: list[str] = []
    for shard in sorted(output_path.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as weights:
            for key in weights.keys():
                dtype = str(weights.get_slice(key).get_dtype()).upper()
                if key.endswith("weight_scale_inv") or "F8" in dtype:
                    invalid_tensors.append(f"{key} ({dtype})")
                    if len(invalid_tensors) >= 5:
                        break
        if invalid_tensors:
            break
    if invalid_tensors:
        raise RuntimeError(
            "Ministral3 dense merge still contains FP8 tensors or scale buffers: "
            + ", ".join(invalid_tensors)
        )


def merge_adapter_model(
    base_model: str,
    adapter: str,
    output: str,
    *,
    precision: str = "bf16",
) -> Path:
    """Materialize one adapter as a standalone model for ablation evaluation."""
    tokenizer = load_tokenizer(adapter)
    model = load_causal_model(base_model, precision=precision)
    family = model_family(base_model)
    ministral3_dense_merge = family == "ministral3" and precision in {"bf16", "fp16", "fp32"}
    model.resize_token_embeddings(len(tokenizer), mean_resizing=family not in {"gemma4", "ministral3"})
    merged = PeftModel.from_pretrained(model, adapter, is_trainable=False).merge_and_unload()
    # Unsupported FP8 checkpoints (notably Ministral3 on RTX 3090) are
    # dequantized at load time. Saving in the checkpoint's original format
    # would write the raw float8 tensors and scale buffers again, while the
    # merged config no longer advertises FP8. Reloading that inconsistent
    # checkpoint silently ignores the scales and produces garbage text.
    if ministral3_dense_merge:
        merged.config.quantization_config = None
        text_config = getattr(merged.config, "text_config", None)
        if text_config is not None:
            text_config.quantization_config = None
    output_path = Path(output)
    temporary_path = output_path.with_name(f".{output_path.name}.merge-tmp")
    if temporary_path.exists():
        shutil.rmtree(temporary_path)
    temporary_path.mkdir(parents=True, exist_ok=True)
    save_kwargs = build_merge_save_kwargs(family, precision)
    merged.save_pretrained(temporary_path, **save_kwargs)
    tokenizer.save_pretrained(temporary_path)
    (temporary_path / "merge_manifest.json").write_text(
        json.dumps(
            {
                "base_model": str(Path(base_model).resolve()),
                "adapter": str(Path(adapter).resolve()),
                "precision": precision,
                "model_family": family,
                "merge_profile": "ministral3_dense" if ministral3_dense_merge else "default",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if ministral3_dense_merge:
        validate_ministral3_dense_output(temporary_path)
    if output_path.exists():
        shutil.rmtree(output_path)
    temporary_path.rename(output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge a trained adapter without modifying the source checkpoint.")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    args = parser.parse_args()
    output = merge_adapter_model(
        args.base_model,
        args.adapter,
        args.output,
        precision=args.precision,
    )
    print(f"Merged model saved to {output}")


if __name__ == "__main__":
    main()
