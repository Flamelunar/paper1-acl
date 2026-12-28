"""LoRA supervised fine-tuning on Direct sender completions only."""
import json
import sys
from pathlib import Path

import torch

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent))
from common.ctom import direct
from Baseline4_Strategic.train import token_logp


def examples(scenarios):
    root = Path(direct.CFG["dataset"]).parents[1]
    key = "CToMPersu_Train/CToMPersu_Train.json"
    if direct.digest(root / key) != json.loads((root / "split101.json").read_text())["sha256"][key]:
        raise ValueError("Unexpected training file")
    records = json.loads((root / key).read_text())
    ids = json.loads((root / "sft3000.json").read_text())
    if len(ids) != 3000 or ids != sorted(set(ids)) or not 0 <= ids[0] <= ids[-1] < len(records):
        raise ValueError("Expected 3000 distinct original Train indices")
    selected = set(ids)
    samples, skipped = [], []
    for index, (record, scenario) in enumerate(zip(records, scenarios, strict=True)):
        if index not in selected:
            continue
        if record["scenario"] != scenario:
            raise ValueError(f"Mismatching training scenario {index}")
        history = []
        for line in record["dialog"]:
            line = line.strip()
            if line.startswith(("persuader:", "persuadee:")):
                history.append(line)
            elif history and history[-1] in ("persuader:", "persuadee:"):
                history[-1] += " " + line
            else:
                break
        else:
            roles = ["persuader", "persuadee"] * 4
            if len(history) in (6, 8) and all(
                    line.startswith(roles[i] + ":") and line.partition(":")[2].strip()
                    for i, line in enumerate(history)):
                for i in range(0, len(history), 2):
                    row = dict(scenario=scenario, dialogue=history[:i])
                    samples.append((direct.prompt(row, "persuader", i//2 + 1), history[i]))
                continue
        skipped.append(index)
    print("Sender examples", len(samples), "skipped train indices", skipped)
    if skipped or len(samples) != 11000:
        raise ValueError("Incomplete original SFT dialogues")
    return samples


def train_step(policy, tok, receiver, optimizer, batch, group_size, seed):
    policy.train()
    optimizer.zero_grad(set_to_none=True)
    losses = []
    for prompt, target in batch:
        chat = [dict(role="user", content=prompt)]
        prefix = tok.apply_chat_template(chat, add_generation_prompt=True, return_dict=False, enable_thinking=False)
        full = tok.apply_chat_template(chat + [dict(role="assistant", content=target)],
                                       add_generation_prompt=False, return_dict=False, enable_thinking=False)
        if full[:len(prefix)] != prefix:
            raise ValueError("Assistant boundary changed")
        eos = policy.generation_config.eos_token_id
        stops = {eos} if isinstance(eos, int) else set(eos)
        end = next((i+1 for i in range(len(prefix), len(full)) if full[i] in stops), None)
        if end is None:
            raise ValueError(f"Assistant EOS missing: stops={stops}, template tail={full[-3:]}")
        loss = -token_logp(policy, (torch.tensor(full[:end]), len(prefix))).mean()
        (loss / len(batch)).backward()
        losses.append(float(loss.detach()))
    norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return dict(loss=sum(losses)/len(losses), gradient_norms=[float(norm)])


if __name__ == "__main__":
    from common.direct_training import run
    run(BASE, "sft", train_step, examples)
