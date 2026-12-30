"""Compare a single Dev decision to the reference produced with the original weights."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "our-pmm/pmm"))
model = str(Path(os.getenv("PMM_MODELS", ROOT / "models")).resolve() / "Qwen3.5-9B")
os.environ.update(PMM_WORLD_MODEL=model, PMM_PERSUADER=model, HF_HUB_OFFLINE="1",
                  TOKENIZERS_PARALLELISM="false")
import torch
from actor import Planner, SEARCH, direct
from benchdata import cases
from fit import adapter, root
from common.locks import gpu_lock


def fingerprint(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@torch.inference_mode()
def decide(stage, scenario):
    # P2 and the world model share a backbone. Proposals use the adapter-disabled model.
    path = None if stage == "base" else adapter(stage, root("q35"))
    engine = direct.Engine()
    engine.load(model)
    planner = Planner(path, SEARCH, stage)
    row = dict(scenario=scenario, dialogue=[])
    result, = planner.reply(engine, [row], turn=1, seed=101010000)
    t = result["trace"]
    branches = t["branches"]
    selected = t["selected"]
    if len(branches) != 3 or result["utterance"] != branches[selected]["action"]:
        raise ValueError("Malformed candidate selection")
    for b in branches:
        if len(b["p"]) != 5 or abs(sum(b["p"]) - 1) > 1e-5 or not all(
                math.isfinite(x) and 0 <= x <= 1 for x in b["p"]):
            raise ValueError("Invalid state probabilities")
    return dict(selected=selected, depth=t["matched_depth"],
                selected_sha256=fingerprint(result["utterance"]),
                candidate_sha256=[fingerprint(b["action"]) for b in branches],
                probabilities=[b["p"] for b in branches])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", type=Path, default=HERE / "dev-reference.json")
    ap.add_argument("--record", action="store_true", help="Print a fresh reference without comparing")
    args = ap.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Make exactly one GPU visible")
    uid, scenario = next(cases("dev"))
    result = dict(case_id=uid, seed=101, turn=1, stages={})
    with gpu_lock():
        for stage in ("base", "sft", "grpo"):
            result["stages"][stage] = decide(stage, scenario)
            print(stage, "selected index", result["stages"][stage]["selected"], flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    if args.record:
        print("REFERENCE", json.dumps(result, separators=(",", ":")))
        return
    expected = json.loads(args.reference.read_bytes())
    if [result[k] for k in ("case_id", "seed", "turn")] != [
            expected[k] for k in ("case_id", "seed", "turn")]:
        raise ValueError("Dev input changed")
    for stage, got in result["stages"].items():
        ref = expected["stages"][stage]
        for k in ("selected", "depth", "selected_sha256", "candidate_sha256"):
            if got[k] != ref[k]:
                raise ValueError(f"{stage}: {k} differs")
        diff = max(abs(x-y) for a, b in zip(got["probabilities"], ref["probabilities"], strict=True)
                   for x, y in zip(a, b, strict=True))
        if diff > 1e-5:
            raise ValueError(f"{stage}: probability difference {diff}")
        print(stage, uid, "selection and candidate hashes match, max probability delta", diff)


if __name__ == "__main__":
    main()
