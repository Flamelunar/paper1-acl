"""Single-GPU batched Direct baseline on CToMPersu. BF16 models."""
import argparse
import fcntl
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

BASE = Path(__file__).resolve().parent
CFG = json.loads((BASE / "config.json").read_text())
import os
for key in ('persuader','persuadee','dataset'):
    path = BASE.parents[1]/CFG[key]
    CFG[key] = str(Path(os.environ.get('PMM_'+key.upper(),path)).expanduser().resolve())
ROLES = json.loads((BASE / "roles.json").read_text())
ROLES = {key: "".join(value) if isinstance(value, list) else value
         for key, value in ROLES.items()}


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    text = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, indent=2)
    tmp.write_text(text + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def log(*args):
    print(datetime.now().isoformat(timespec="seconds"), *args, flush=True)


def configure_stops(model, tok):
    """Qwen3.5 may ship only endoftext in the model config, but chat ends with im_end."""
    if model.config.model_type not in ("qwen3_5", "qwen3_5_text"):
        return
    eos = model.generation_config.eos_token_id
    stops = [eos] if isinstance(eos, int) else list(eos or [])
    for name in ("<|im_end|>", "<|endoftext|>"):
        token = tok.convert_tokens_to_ids(name)
        if token is None or tok.convert_ids_to_tokens(token) != name:
            raise ValueError(f"Missing Qwen chat token {name}")
        stops.append(token)
    if tok.eos_token_id is None:
        raise ValueError("Missing tokenizer EOS")
    model.generation_config.eos_token_id = list(dict.fromkeys([tok.eos_token_id, *stops]))


class Engine:
    def __init__(self):
        self.resident = {}

    path = None
    model = None

    # Optional serial residency on small GPUs. Do not enable during training.
    active = None

    def activate(self, path):
        if os.getenv("PMM_OFFLOAD") != "1":
            return
        import weakref
        previous = Engine.active() if Engine.active else None
        if previous is not None and previous.model is not None and (previous is not self or previous.path != path):
            previous.model.to("cpu")
            torch.cuda.empty_cache()
        if path in self.resident:
            self.resident[path][0].to("cuda")
        Engine.active = weakref.ref(self)

    def load(self, path):
        self.activate(path)
        if self.path == path:
            return
        if path in self.resident:
            self.model, self.tok = self.resident[path]
            self.path = path
            return
        if len(self.resident) >= 2:
            raise ValueError("Only the two dialogue models may be loaded")
        log("loading", path)
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0},
            attn_implementation="sdpa").eval()
        configure_stops(self.model, self.tok)
        self.path = path
        self.resident[path] = (self.model, self.tok)
        layers = sum(type(m).__name__ == "Linear8bitLt" for m in self.model.modules())
        if layers or self.model.dtype!=torch.bfloat16 or any(p.device.type != "cuda" for p in self.model.parameters()):
            raise RuntimeError("BF16 GPU residency check failed")
        log(path, "quantized layers", layers, "resident GiB", torch.cuda.memory_allocated()/2**30)

    def encode(self, prompts, prefix=""):
        self.activate(self.path)
        texts = [self.tok.apply_chat_template([{"role": "user", "content": p}],
                 tokenize=False, enable_thinking=False, add_generation_prompt=True) + prefix for p in prompts]
        return self.tok(texts, add_special_tokens=False, padding=True, return_tensors="pt",
                        return_token_type_ids=False).to("cuda")

    @torch.inference_mode()
    def complete(self, prompts, seed, *, plan_limit=None, rank_info=None):
        """Allow natural EOS. Never save a length-truncated reply as complete."""
        inputs = self.encode(prompts)
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            raise ValueError("Missing model EOS")
        stops = torch.as_tensor(eos, device=inputs.input_ids.device).reshape(-1)
        budget = plan_limit or CFG["max_new_tokens"]
        guard = 2048 if rank_info is not None else 1024
        if rank_info is not None and len(prompts) != 1:
            raise ValueError("Rank diagnostics require one decision")
        while True:
            torch.manual_seed(seed)
            cfg = GenerationConfig(do_sample=True, temperature=CFG["temperature"],
                                   top_p=CFG["top_p"], top_k=0, max_new_tokens=budget,
                                   pad_token_id=self.tok.pad_token_id, eos_token_id=eos)
            seq = self.model.generate(**inputs, generation_config=cfg)
            generated = seq[:, inputs.input_ids.size(1):]
            finished = torch.isin(generated, stops).any(dim=1)
            if rank_info is not None:
                rank_info.update(window=budget, finished=bool(finished.all().item()))
            if finished.all().item() or plan_limit or (rank_info is not None and budget >= guard):
                return self.tok.batch_decode(generated, skip_special_tokens=True)
            if budget >= guard:
                missing = (~finished).nonzero().flatten().tolist()
                raise RuntimeError(f"No EOS at safety guard for rows {missing}, seed {seed}")
            # Replay the same batch with the same seed, never resample for quality.
            budget *= 2
            log("Extending generation window", budget, "seed", seed)

    def speak(self, prompts, role, seed, attempt=0):
        raw = self.complete(prompts, seed)
        replies = []
        for index, text in enumerate(raw):
            reply = re.sub(r"^(?:\s*(?:persuader|persuadee)\s*:\s*)+", "", text, flags=re.I)
            reply = re.split(r"\b(?:persuader|persuadee)\s*:", reply, flags=re.I)[0].strip()
            if not reply:
                if attempt >= 2:
                    raise ValueError(f"Empty {role} reply: {text!r}")
                retry_seed = seed + 1000000000 + index
                retry = self.speak([prompts[index]], role, retry_seed, attempt+1)[0]
                retry.setdefault("empty_attempts", []).insert(0, dict(raw=text, seed=seed))
                retry.setdefault("retry_seed", retry_seed)
                replies.append(retry)
                continue
            replies.append(dict(raw=text, utterance=f"{role}: {reply}"))
        return replies


def render(template, **values):
    return re.sub(r"{([a-z_]+)}", lambda m: values[m[1]], template)


def prompt(row, role, turn, *, preparation=None):
    """Use the unmodified Direct templates, with one private insert for the persuader."""
    s = row["scenario"]
    public = dict(background=s["background"], dialogue="\n".join(row["dialogue"]))
    if role == "persuader":
        base = render(ROLES["opening" if turn == 1 else "followup"], **public,
                      goal=s["goal"], domain=", ".join(s["domain"]))
        if preparation is None:
            return base
        head, marker, tail = base.rpartition("Output requirements:")
        if not marker or not preparation.strip():
            raise ValueError("Missing output requirements or private preparation")
        return (head + "Private preparation (do not quote or disclose):\n"
                + preparation.strip() + "\n" + marker + tail)
    if role != "persuadee" or preparation is not None:
        raise ValueError("Only the persuader can receive private preparation")
    return render(ROLES["persuadee"], **public, end_flag=json.dumps(turn == CFG["rounds"]),
                  **{k: json.dumps(s[k], ensure_ascii=False) for k in ("preventive", "generative")})


def stage(engine, folder, rows, turn, key, seed):
    """Save each completed batch before proceeding. Reconstruct history by replaying files."""
    size = CFG["batch_size"]
    stage_name = f"r{turn}_{key}"
    for i in range(0, len(rows), size):
        batch = rows[i:i+size]
        ids = [r["id"] for r in batch]
        file = folder / f"{stage_name}_{i:04}.json"
        rng = seed * 1000000 + turn * 10000 + (5000 if key == "persuadee" else 0) + i
        cached = file.exists()
        if cached:
            saved = json.loads(file.read_text())
            if saved["ids"] != ids or saved["rng"] != rng:
                raise RuntimeError(f"Incompatible checkpoint: {file}")
            outputs = saved["outputs"]
        else:
            outputs = engine.speak([prompt(r, key, turn) for r in batch], key, rng)
            write(file, dict(ids=ids, rng=rng, outputs=outputs))
        for row, result in zip(batch, outputs, strict=True):
            text = result["utterance"]
            if not text.startswith(key + ": ") or not text.split(":", 1)[1].strip():
                raise ValueError(f"Invalid reply in {file}")
            row["dialogue"].append(text)
            row["raw"].append(result["raw"])
        if cached and i + size < len(rows):
            continue
        log(seed, stage_name, min(i+size, len(rows)), "/", len(rows),
            "peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2))


def experiment(engine, data, seed, root):
    folder = root / str(seed)
    cache = folder / "batches"
    cache.mkdir(parents=True, exist_ok=True)
    rows = [dict(id=f"ctom-{i:04}", scenario=s, seed=seed, dialogue=[], raw=[], checks=[])
            for i, s in enumerate(data, 1)]
    output = folder / "full_dialogues.json"
    previous = json.loads(output.read_text()) if output.exists() else []
    completed = len(previous[0]["dialogue"]) // 2 if previous else 0
    if completed > 4 or (previous and len(previous) != len(rows)):
        raise ValueError("Unexpected dialogue snapshot")
    for t in range(1, 5):
        for role in ("persuader", "persuadee"):
            required = [cache / f"r{t}_{role}_{i:04}.json"
                        for i in range(0, len(rows), CFG["batch_size"])]
            if not all(f.exists() for f in required):
                if t <= completed:
                    raise RuntimeError("Missing saved batches for a completed round")
                for path in (CFG["persuader"], CFG["persuadee"]):
                    engine.load(path)
                engine.load(CFG[role])
            stage(engine, cache, rows, t, role, seed)
        if t == completed and rows != previous:
            raise RuntimeError("Cached dialogue differs from previous snapshot")
        if t > completed:
            write(output, rows)
        log("complete rounds", t, "of 4", len(rows), "records")
    if any(len(r["dialogue"]) != 8 or len(r["raw"]) != 8 for r in rows):
        raise RuntimeError("Incomplete four-round dialogue")
    write(folder / "generation_complete.json",
          dict(records=len(rows), rounds=4, utterances=8*len(rows), sha256=digest(output)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="4 rows, separate seed and output")
    args = parser.parse_args()
    source = Path(CFG["dataset"])
    data = [r["scenario"] for r in json.loads(source.read_text())]
    if len(data) != 525 or len({d for s in data for d in s["domain"]}) != 35:
        raise ValueError("Unexpected split")
    seeds = [47] if args.smoke else CFG["seeds"]
    if args.smoke:
        data = data[:4]
    root = BASE / "exp_data" / ("smoke_int8" if args.smoke else "ctom_int8_v1")
    root.mkdir(parents=True, exist_ok=True)
    lock = (root.parent / ".direct.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if CFG["rounds"] != 4:
        raise ValueError("This protocol requires four rounds")
    files = [source, BASE/"config.json", BASE/"roles.json", Path(__file__)]
    for model in (CFG["persuader"], CFG["persuadee"]):
        files.extend(Path(model)/k for k in ("config.json","generation_config.json","tokenizer_config.json"))
    manifest = dict(config=CFG, seeds=seeds, n=len(data), dtype="LLM.int8 + BF16", mode="generation_only",
                    unique=len({json.dumps(s,sort_keys=True) for s in data}),
                    gpu=torch.cuda.get_device_name(), torch=torch.__version__, transformers=transformers.__version__,
                    hashes={str(f):digest(f) for f in files})
    path = root / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise RuntimeError("Protocol changed. Use a new output version.")
    write(path, manifest)
    engine = Engine()
    for seed in seeds:
        experiment(engine, data, seed, root)
    log("DONE", root)


if __name__ == "__main__":
    main()
