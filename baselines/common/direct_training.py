"""Shared CLI for the Direct SFT and subsequent GRPO."""
import argparse
import os
import json
import random
import shutil
import tempfile
from pathlib import Path

import torch
from peft import PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

import run_prompts as runner
from Baseline4_Strategic import train as core
from common import retention
from common.ctom import direct, freeze

CFG = direct.CFG
SENDER = Path(CFG["persuader"]).name
SENDER_ROOT = runner.ctom.ROOT / "weights/senders" / SENDER
SFT_PATH = SENDER_ROOT / "Baseline6_SFT/lora/step-001375"
if SENDER == "Qwen2.5-7B-Instruct" and os.getenv("PMM_SFT"):
    SFT_PATH = Path(os.environ["PMM_SFT"])

def check_sender(path):
    if path == SFT_PATH:
        manifest = json.loads((path.parent / "manifest.json").read_text())
        index = Path(CFG["dataset"]).parents[1] / "sft3000.json"
        if (manifest.get("examples") != 11000 or manifest.get("total_steps") != 1375
                or manifest.get("sft_indices") != direct.digest(index)):
            raise ValueError("Use the sender trained on sft3000.json")
    cfg = json.loads((path / "adapter_config.json").read_text())
    if Path(cfg["base_model_name_or_path"]).name != SENDER:
        raise ValueError(f"Wrong sender adapter for {SENDER}: {path}")



def load_sft(checkpoint):
    tok = AutoTokenizer.from_pretrained(CFG["persuader"], local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        CFG["persuader"], device_map={"": 0}, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="sdpa")
    direct.configure_stops(base, tok)
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = (PeftModel.from_pretrained(base, str(checkpoint), is_trainable=True)
             if checkpoint else get_peft_model(base, core.lora_config()))
    return model, tok, None


def save(folder, policy, optimizer, step, updates):
    target = folder / f"step-{step:06d}"
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp) / "adapter"
        policy.save_pretrained(stage, safe_serialization=True, selected_adapters=["default"])
        torch.save(dict(step=step, updates=updates, optimizer=optimizer.state_dict()),
                   stage / "state.pt")
        stage.rename(target)
    direct.write(folder / "progress.json", dict(step=step, updates=updates, latest=target.name))
    for old in checkpoints(folder)[:-3]:
        shutil.rmtree(old)


def checkpoints(folder):
    return sorted(p for p in folder.glob("step-[0-9]*") if p.name[5:].isdigit() and not p.is_symlink()
                  and (p/"adapter_config.json").is_file()
                  and (p/"state.pt").is_file() and (p/"adapter_model.safetensors").is_file())


class AdapterDirect(runner.Direct):
    def __init__(self, checkpoint, name):
        self.name = name
        self.checkpoint = checkpoint

    def reply(self, engine, batch, turn, seed):
        if not isinstance(engine.model, PeftModel):
            engine.model = PeftModel.from_pretrained(engine.model, str(self.checkpoint),
                                                     is_trainable=False).eval()
            engine.resident[self.model] = engine.model, engine.tok
        return super().reply(engine, batch, turn, seed)


def evaluate_adapter(base, mode, checkpoint, manifest, data):
    if not checkpoint:
        raise ValueError("Train a sender adapter first")
    label = "SFT (LoRA)" if mode == "sft" else "SFT + GRPO"
    method = AdapterDirect(checkpoint, label)
    key = direct.digest(checkpoint / "adapter_model.safetensors")[:12]
    folder = base / "exp_data" / ("run_" + key)
    folder.mkdir(exist_ok=True, parents=True)
    freeze(folder / "manifest.json", dict(training=manifest, adapter=str(checkpoint),
                                          n=len(data), seed=101, batch_size=12, rounds=4))
    retention.snapshot(folder, [Path(p) for p in manifest["hashes"]], runner.ctom.ROOT)
    if not (folder / "generation_complete.json").exists():
        runner.generate(method, folder, data, 101)
        torch.cuda.empty_cache()
    if not (folder / ".complete").exists():
        runner.ctom.evaluate_run(method, folder, data, smoke=True)
    retention.finish(folder)
    print(label, (folder/"summary.json").read_text(), folder)


def sft_checkpoint(folder, hashes, split):
    manifest = folder / "manifest.json"
    saved = checkpoints(folder)
    if not saved or not manifest.exists():
        raise ValueError(f"Complete Baseline6_SFT first: {folder}")
    spec = json.loads(manifest.read_text())
    last = saved[-1]
    if (spec["method"] != "sft" or spec["split"] != split or spec.get("epochs") != 1
            or int(last.name[5:]) != spec["total_steps"]
            or any(spec["hashes"].get(k) != v for k, v in hashes.items())):
        raise ValueError("Incomplete or incompatible SFT checkpoint")
    return last


def run(base, mode, step_fn, prepare=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, help="Stop after this many training batches")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate the latest adapter")
    parser.add_argument("--root", type=Path, default=(SENDER_ROOT if mode == "sft" else runner.ctom.ROOT / "weights") / base.name)
    if mode == "grpo":
        parser.add_argument("--group-size", type=int, choices=[8], default=8)
        parser.add_argument("--sft-dir", type=Path, default=runner.ctom.ROOT /
                            "weights/Baseline6_SFT/lora")
    args = parser.parse_args()
    if args.steps is not None and (args.steps < 1 or args.evaluate):
        parser.error("--steps requires training and a positive step count")
    if (CFG["rounds"], CFG["batch_size"]) != (4, 12):
        parser.error("Expected Direct four-round batch-12 configuration")
    datasets = core.splits()
    count = getattr(args, "group_size", 1)
    folder = args.root.resolve() / (f"group-{count}" if mode == "grpo" else "lora")
    files = [base/"train.py", Path(__file__), Path(core.__file__), Path(direct.__file__),
             direct.BASE/"roles.json", direct.BASE/"config.json", Path(runner.__file__),
             Path(runner.ctom.__file__), runner.ctom.ROOT/"evaluation/judge.json",
             runner.ctom.ROOT/"evaluation/evaluate.py"]
    files.append(Path(CFG["dataset"]).parents[1]/"sft3000.json")
    hashes = {str(f): direct.digest(f) for f in files}
    lr = 5e-7 if mode == "grpo" else 5e-5
    size = 1 if mode == "grpo" else 8
    spec = dict(sender=SENDER, method=mode, seed=101, group=count, lr=lr, batch_size=size, hashes=hashes,
                split=direct.digest(Path(CFG["dataset"]).parents[1]/"split101.json"))
    if mode == "sft":
        spec["sft_indices"] = direct.digest(files[-1])
        if SENDER == "Qwen3.5-9B" and os.getenv("PMM_CH1_REPLAY") == "1":
            spec["gradient_checkpointing"] = False
    with core.gpu_lock(folder):
        data = prepare(datasets["Train"]) if prepare else datasets["Train"]
        total = (len(data) + size - 1) // size
        spec.update(epochs=1, total_steps=total, examples=len(data))
        initial = None
        if mode == "grpo":
            sft_files = [base.parent/"Baseline6_SFT/train.py", *files[1:]]
            initial = sft_checkpoint(args.sft_dir.resolve(), {str(f): direct.digest(f) for f in sft_files}, spec["split"])
            spec.update(reward="any_private_acceptance", initial=str(initial),
                        sft_hashes={f: direct.digest(initial/f) for f in
                                    ("adapter_model.safetensors", "adapter_config.json", "../manifest.json")})
        folder.mkdir(exist_ok=True, parents=True)
        freeze(folder/"manifest.json", spec)
        saved = checkpoints(folder)
        last = saved[-1] if saved else None
        if args.evaluate:
            if not last or int(last.name[5:]) != total:
                raise ValueError("Complete one epoch before formal evaluation")
            return evaluate_adapter(base, mode, last, spec, datasets["Eval"])
        random.Random(101).shuffle(data)
        stop = min(total, args.steps or total)
        start = int(last.name[5:]) if last else 0
        if start >= stop:
            print("Already trained", start)
            return
        torch.manual_seed(101)
        if mode == "sft":
            policy, tok, receiver = load_sft(last)
            if spec.get("gradient_checkpointing") is False:
                policy.gradient_checkpointing_disable()
        else:
            policy, tok, receiver = core.load_models(last or initial)
            policy.load_adapter(str(initial), "sft_ref", is_trainable=False)
            policy.set_adapter("default")
            if any(p.requires_grad for n, p in policy.named_parameters() if ".sft_ref." in n):
                raise RuntimeError("Reference must stay frozen")
        params = [p for p in policy.parameters() if p.requires_grad]
        assert params and all("lora_" in n for n,p in policy.named_parameters() if p.requires_grad)
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0)
        updates = 0
        if last:
            state = torch.load(last/"state.pt", map_location="cpu", weights_only=True)
            assert state["step"] == start
            optimizer.load_state_dict(state["optimizer"])
            updates = state["updates"]
        for step in range(start+1, stop+1):
            batch = data[(step-1)*size:step*size]
            metrics = step_fn(policy, tok, receiver, optimizer, batch if prepare else batch[0],
                              count, 101000 + step * 1000)
            updates += len(metrics["gradient_norms"])
            direct.log(mode, step, "/", total, metrics, "updates", updates,
                       "peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 3))
            if step == stop or step % (50 if prepare else 1) == 0:
                save(folder, policy, optimizer, step, updates)
