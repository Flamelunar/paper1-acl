"""Check Chapter 1 inputs, scores and optional installed weights with Python 3.11+."""
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METHODS = {
    "Direct": "direct", "CoT": "cot", "ToMAP-Prompt": "tomap",
    "Strategic v8": "strategic", "MA²P v8": "ma2p", "SFT": "sft",
    "SFT + TRL GRPO": "grpo", "Our-PMM": "pmm",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def check_tables(config):
    with (HERE / "main.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    detail = {(r["sender"], r["method"], r["dataset"]): r for r in rows}
    require(len(rows) == len(detail) == config["runs"] == 48, "expected 48 distinct groups")
    for r in rows:
        require(int(r["seed"]) == config["seed"] == 101, "seed")
        require(0 <= float(r["first"]) <= float(r["success"]) <= 100, "percentage range")
        require(1 <= float(r["avg_turn"]) <= 4, "turn range")
    with (HERE / "table3.csv").open(encoding="utf-8", newline="") as f:
        table = list(csv.reader(f))[1:]
    require(len(table) == len({tuple(r[:2]) for r in table}) == 24, "expected 24 table rows")
    for sender, label, *metrics in table:
        values = [detail[(sender, METHODS[label], dataset)][key]
                  for dataset in ("ctom", "daily") for key in ("success", "first", "avg_turn")]
        require(metrics == values, f"score mismatch for {sender} {label}")
    text = (ROOT / "exp-plan/01-主实验.md").read_text(encoding="utf-8")
    block = text.split("**表 3", 1)[1].split("</table>", 1)[0]
    paper = [[html.unescape(re.sub(r"<[^>]+>", "", cell)) for cell in re.findall(r"<td>(.*?)</td>", row)]
             for row in re.findall(r"<tr>(.*?)</tr>", block, re.S) if "<td>" in row]
    require(paper == [r[1:] for r in table], "paper table and CSV differ")
    require(len(rows)*300 == config["dialogues"] == 14400, "dialogue count")
    require(config["dialogues"] * config["turns"] == config["judgements"] == 57600, "judgement count")
    print("Verified 48 aggregate rows and 144 paper metrics")


def check_weights(dest, config, release):
    assets = {a["name"]: a for a in release["adapters"]}
    require(len(assets) == len(config["adapters"]) == 8, "adapter count")
    for name, info in config["adapters"].items():
        artifact = assets[info["asset"]["name"]]
        require(artifact["sha256"] == info["asset"]["sha256"], name)
        for rel, expected in artifact["files"].items():
            require(sha(dest / rel) == expected, rel)
        folder = dest / info["directory"]
        require(sha(folder / "adapter_model.safetensors") == info["sha256"], name)
        require(sha(folder / "adapter_config.json") == info["config_sha256"], name)
        require(read(folder / "adapter_config.json")["base_model_name_or_path"] == info["model"], name)
        if info["role"] == "WM":
            stage = folder.parent
            plan = stage.parent / "logs" / ("plan.json" if name == "WM.sft" else "grpo_plan.json")
            state = read(stage / "complete.json")
            require(state["adapter"] == folder.name and state["sha256"] == info["sha256"], name)
            require(read(stage / "config.json")["plan"] == sha(plan), name)
            if name == "WM.grpo":
                parent = config["adapters"]["WM.sft"]
                require(read(plan)["reference"] == parent["sha256"], name)
                require(read(plan)["reference_config"] == parent["config_sha256"], name)
        elif info["stage"] == "sft-grpo":
            meta = read(folder / "training.json")
            require(meta["steps"] == meta["scenarios"] == 500 and meta["group"] == 8, name)
            require(meta["sft"] == config["adapters"][info["role"] + ".sft"]["sha256"], name)
        else:
            meta = read(folder.parent / "manifest.json")
            require(meta["sft_indices"] == sha(ROOT / "data/CToMPersu/sft3000.json"), name)
    print("Verified 8 installed adapters and their parent references")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--installed", type=Path, help="Check adapters under this checkout")
    parser.add_argument("--base", type=Path, help="Check the original Qwen3.5-9B folder")
    args = parser.parse_args()
    config = read(HERE / "run.json")
    for row in (HERE / "inputs.sha256").read_text(encoding="utf-8").splitlines():
        expected, filename = row.split("  ", 1)
        require(sha(ROOT / filename) == expected, filename)
    require(config["test_index_sha256"] == sha(ROOT / "exp-plan/test-index.csv"), "test index")
    print("Verified training data and test index")
    check_tables(config)
    release = read(HERE / "release-files.json")
    if args.installed:
        check_weights(args.installed, config, release)
    if args.base:
        for item in read(HERE / "base.json")["files"]:
            require(sha(args.base / item["Path"]) == item["Sha256"], item["Path"])
        print("Verified the 17 Qwen3.5-9B files")


if __name__ == "__main__":
    main()
