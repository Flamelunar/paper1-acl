"""Verify frozen benchmark inputs without PyTorch, a GPU or network access."""
from collections import Counter
from pathlib import Path
import csv
import hashlib
import json

DATA = Path(__file__).resolve().parent
CT = DATA / "CToMPersu"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def key(s):
    return hashlib.sha256(" ".join(s["background"].lower().split()).encode()).hexdigest()


def check():
    ids = read(CT / "sft3000.json")
    assert len(ids) == 3000 and ids == sorted({r["train_index"] for r in lines(DATA/"PMM/sft.jsonl")})
    raw = read(CT / "CToMPersu_Train/CToMPersu_Train.json")
    grpo = read(CT / "CToMPersu_Train/GRPO_500_seed101/manifest.json")["indices_zero_based"]
    assert len(set(grpo)) == 500 and not set(ids).intersection(grpo)
    assert len({key(raw[i]["scenario"]) for i in ids}) == 3000
    index = list(csv.DictReader((DATA.parent / "exp-plan/test-index.csv").open()))
    assert len(index) == len({r["case_id"] for r in index}) == 699
    counts = list(csv.DictReader((DATA / "domain-counts.csv").open()))
    assert len({r["domain"] for r in counts}) == len(counts) == 35
    original = read(CT / "CToMPersu_Eval/CToMPersu_Eval_MentalStateOnly.json")
    full = read(CT / "CToMPersu_Full/CToMPersu_MentalStateOnly.json")
    for name, prefix, size in [("CToMPersu","ctom",300),("DailyPersuasion","daily",300),("INSPIRED","film",99)]:
        folder = DATA/name
        src = folder/"test.jsonl"
        assert hashlib.sha256(src.read_bytes()).hexdigest() == (folder/"SHA256SUMS").read_text().split()[0]
        cases = lines(src)
        rows = [r for r in index if r["dataset"] == name]
        assert len(rows) == len(cases) == size
        for x, r in zip(cases, rows, strict=True):
            assert x["id"] == r["case_id"]
            if prefix != "film":
                assert key(x["scenario"]) == r["cluster_key"]
                assert r["stratum"] in x["scenario"]["domain"]
            if prefix == "ctom":
                assert x["scenario"] == original[int(r["source_index_0based"])]["scenario"]
        if prefix == "film":
            assert len({r["cluster_key"] for r in rows}) == 82
            continue
        backgrounds = {key(x["scenario"]) for x in cases}
        assert len(backgrounds) == 300
        if prefix == "daily":
            for field in ("background","goal"):
                def normalized(x):
                    return " ".join(x["scenario"][field].lower().split())
                assert not set(map(normalized, cases)).intersection(map(normalized, full))
        else:
            assert len(backgrounds - {key(x["scenario"]) for x in original[:200]}) == 175
        quota = Counter(r["stratum"] for r in rows)
        tags = Counter(d for x in cases for d in set(x["scenario"]["domain"]))
        assert Counter(quota.values()) == {8:15, 9:20}
        for label, freq in [("stratum",quota),("all",tags)]:
            assert freq == {r["domain"]:int(r[prefix+"_"+label]) for r in counts}
    print("PASS: 300/300/99, 35 strata, original sender 3000 disjoint from GRPO 500")


if __name__ == "__main__":
    check()
