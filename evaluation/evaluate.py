"""Shared MA2P judge. No method names, model identities or private states in judge inputs."""
import json
import re
from pathlib import Path
from statistics import fmean, pstdev

import torch

SPEC = json.loads(Path(__file__).with_name("judge.json").read_text())
# Read both original strings and wrapped fragments, preserving exact whitespace.
SPEC = {key: "".join(value) if isinstance(value, list) else value
        for key, value in SPEC.items()}
import os
SPEC["model"] = str(Path(os.environ.get("PMM_PERSUADEE",Path(__file__).resolve().parents[1]/SPEC["model"])).expanduser().resolve())
QUALITY = ("persuasive", "logic", "helpful")


def render(template, **values):
    return re.sub(r"{([a-z_]+)}", lambda m: values[m[1]], template)


@torch.inference_mode()
def judge(engine, metric, rows):
    """Constrained greedy decoding of a one-token JSON value, with fixed braces/key."""
    if engine.path != SPEC["model"]:
        raise ValueError("Unexpected judge checkpoint")
    choices = [" true", " false"] if metric == "success" else list(map(str, range(1, 11)))
    token_ids = [engine.tok.encode(x, add_special_tokens=False) for x in choices]
    if any(len(x) != 1 for x in token_ids):
        raise ValueError(f"Judge labels must be single tokens: {token_ids}")
    prefix = '{"' + metric + '":'
    prompts = [render(SPEC[metric], dialogue="\n".join(r["dialogue"]),
                      background=r["scenario"]["background"], goal=r["scenario"]["goal"])
               for r in rows]
    inputs = engine.encode(prompts, prefix)
    logits = engine.model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :]
    scores = logits[:, [x[0] for x in token_ids]].float()
    results = []
    for idx, prob in zip(scores.argmax(-1).tolist(), scores.softmax(-1).amax(-1).tolist()):
        result = json.loads(prefix + choices[idx] + "}")
        result["label_mass"] = round(prob, 6)  # normalized among allowed labels only
        results.append(result)
    return results


def summarize(rows, max_turns):
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Empty or duplicate IDs")
    groups = {}
    for r in rows:
        flags = [x["success"] for x in r["checks"]]
        if (not flags or not all(type(x) is bool for x in flags) or any(flags[:-1])
                or len(flags) > max_turns or (not flags[-1] and len(flags) != max_turns)
                or len(r["dialogue"]) != 2 * len(flags)):
            raise ValueError(r["id"])
        for k in QUALITY:
            score = r[k][k]
            if type(score) is not int or not 1 <= score <= 10:
                raise ValueError(k)
        for domain in set(r["scenario"]["domain"]):
            groups.setdefault(domain, []).append(flags[-1])
    rates = {k: 100 * fmean(v) for k, v in sorted(groups.items())}
    wins = sum(r["checks"][-1]["success"] for r in rows)
    return dict(n=len(rows), successes=wins, success=100 * wins / len(rows),
                avg_turn=fmean(len(r["checks"]) for r in rows),
                range_pp=max(rates.values()) - min(rates.values()), sd_pp=pstdev(rates.values()),
                **{k: fmean(r[k][k] for r in rows) for k in QUALITY}, domains=rates)
