"""Merge a PEFT adapter into its local base model for the next PMM stage."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def merge_adapter_model(base_model: str, adapter: str, output: str, *, precision: str = "bf16",
                        add_strategy_tokens: bool = True) -> Path:
    from peft import PeftModel

    from utils.modeling import load_model, load_tokenizer
    from utils.peft_compat import disable_bnb_when_unusable

    disable_bnb_when_unusable()

    tokenizer = load_tokenizer(adapter, add_strategy_tokens=add_strategy_tokens)
    model = load_model(base_model, precision=precision)
    model.resize_token_embeddings(len(tokenizer))
    merged = PeftModel.from_pretrained(model, adapter, is_trainable=False).merge_and_unload()
    output_path = Path(output)
    base_path, adapter_path = Path(base_model).resolve(), Path(adapter).resolve()
    if output_path.resolve() in {base_path, adapter_path}:
        raise ValueError("--output must differ from --base-model and --adapter")
    if output_path.exists():
        raise FileExistsError(f"Refusing to replace an existing checkpoint: {output_path}")
    temporary = output_path.with_name(f".{output_path.name}.merge-tmp")
    if temporary.exists():
        raise FileExistsError(f"Previous merge temporary directory exists: {temporary}")
    temporary.mkdir(parents=True)
    merged.save_pretrained(temporary, safe_serialization=True, max_shard_size="2GB")
    tokenizer.save_pretrained(temporary)
    contract = adapter_path / "training_contract.json"
    if contract.exists():
        shutil.copy2(contract, temporary / "training_contract.json")
    # A replacement prevents stale model shards from a previous merge being
    # silently mixed into the new standalone checkpoint.
    temporary.rename(output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge a PMM LoRA adapter into a standalone local checkpoint.")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--no-strategy-tokens", action="store_true")
    args = parser.parse_args()
    print(f"Merged model saved to {merge_adapter_model(args.base_model, args.adapter, args.output, precision=args.precision, add_strategy_tokens=not args.no_strategy_tokens)}")


if __name__ == "__main__":
    main()
