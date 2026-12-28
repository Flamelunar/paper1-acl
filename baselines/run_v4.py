"""Run one revised sender with the unchanged scheduler and the existing v3 table."""
import json
from pathlib import Path
import re
import sys

import run_prompts as runner
from run_prompts import load_method as load_baseline
from common.ctom import evaluate_run as evaluate_all

HEADING = "## 正式结果 v3"
METHODS = ("ToMAP-Prompt", "Strategic (Dynamic Prompt)", "MA2P")
CONTROLS = {
    "Direct (Zero-shot)": "Baseline1_Direct/exp_data/run_78f25993b8ce",
    "CoT": "Baseline2_CoT/exp_data/run_b3c4e6469201",
}


def load_v4_method(name):
    method, base, files = load_baseline(name)
    if name in ("strategic", "ma2p"):
        # Legacy publishers cannot filter a failed decision. Give this protocol
        # its own snapshot and run key so they cannot reuse its checkpoints.
        method.allow_exclusions = True
        files.append(Path(__file__))
    return method, base, files


def valid_scores(dialogues, evaluations):
    """Determine inclusion from generation traces alone, before looking at scores."""
    ids = [row["id"] for row in dialogues]
    if not ids or len(set(ids)) != len(ids) or ids != [s["id"] for s in evaluations]:
        raise ValueError("Empty, duplicate or misaligned scenario IDs")
    excluded = [row["id"] for row in dialogues
                if any("parse_failure" in trace for trace in row["trace"])]
    if not excluded:
        return None
    invalid = set(excluded)
    valid = [item for item in evaluations if item["id"] not in invalid]
    if not valid:
        raise ValueError("No valid scenarios after parse failures")
    wins = sum(item["success"] for item in valid)
    return dict(n=len(valid), excluded_ids=excluded, successes=wins,
                success=100 * wins / len(valid),
                avg_turn=sum(item["turns"] for item in valid) / len(valid))


valid_tomap_scores = valid_scores  # Compatibility with existing analysis scripts.


def report_scores(folder):
    """Keep the complete audit files intact. Only valid decisions enter the report."""
    rows = json.loads((folder / "full_dialogues.json").read_text())
    filtered = valid_scores(rows, json.loads((folder / "evaluations.json").read_text()))
    if filtered is not None:
        runner.direct.write(folder / "valid_summary.json", filtered)
        scores = filtered
    else:
        scores = json.loads((folder / "summary.json").read_text())
    runner.direct.log("Valid scenarios", scores.get("n", len(rows)), "/", len(rows),
                      "Success (%)", round(scores["success"], 2), "Avg_Turn", round(scores["avg_turn"], 2))
    return scores
