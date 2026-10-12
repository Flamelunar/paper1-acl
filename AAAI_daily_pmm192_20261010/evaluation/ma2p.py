"""MA2P released perception/planning templates under a fixed shared environment."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
from evaluation.revision_prompts import history_text, utterance_prompt, FACT_POLICY, grounding_feedback
from evaluation.revision_schema import single_text, strict_json, meaningful_text
from evaluation.ledger import RequestLedger


def render(root: Path, name: str, *args: Any) -> str:
    text = (root / "method" / name).read_text(encoding="utf-8").strip()
    parts = text.split("{}")
    if len(parts) - 1 != len(args):
        raise ValueError(f"MA2P template argument mismatch: {name}")
    result = parts[0]
    for value, tail in zip(args, parts[1:]):
        if value is None:
            raise ValueError(f"Missing MA2P template input: {name}")
        result += (json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)) + tail
    return result


def parse_named(raw: str, name: str) -> dict[str, Any] | None:
    value = strict_json(raw)
    return value[name] if value is not None and isinstance(value.get(name), dict) else None


def strategy_map(raw: str) -> dict[str, str] | None:
    envelope = strict_json(raw)
    if envelope is None or set(envelope) != {"strategy"}:
        return None
    value = envelope["strategy"]
    if (not isinstance(value, dict) or set(value) != {"key direction", "recommended_action"}
            or not all(meaningful_text(v) for v in value.values())):
        return None
    return {k: v.strip() for k, v in value.items()}


def perception_map(raw: str, catalog: list[str] | None = None) -> dict[str, Any] | None:
    sections = strict_json(raw)
    if sections is None or set(sections) != {"preventive", "generative", "meta_strategy"}:
        return None
    if not meaningful_text(sections["meta_strategy"]) or (catalog is not None and sections["meta_strategy"] not in catalog):
        return None
    if not all(isinstance(v, dict) and set(v) == {"content", "belief", "desire"}
               and all(meaningful_text(s) for s in v.values())
               for v in (sections["preventive"], sections["generative"])):
        return None
    return sections


def choose_meta_strategy(item: dict[str, Any], path: Path) -> dict[str, Any]:
    kb = json.loads(path.read_text(encoding="utf-8"))
    # Released success counts have no split/provenance metadata. Use only the
    # static principle names, never tune selection from those outcome statistics.
    catalog = sorted(kb["strategy_domain_stats"])
    if not catalog or not all(meaningful_text(name) for name in catalog):
        raise ValueError("MA2P knowledge base is empty")
    return {"available_meta_strategies": catalog, "outcome_statistics_used": False,
            "selection_rule": "untouched_WM_selects_from_static_catalog_and_public_context"}


def ma2p_action(item: dict[str, Any], turns: list[dict[str, Any]], ledger: RequestLedger, cfg: Any,
                turn: int, *, node_prefix: str | None = None) -> dict[str, Any]:
    root, kb = Path(cfg.ma2p_root), Path(cfg.ma2p_kb)
    meta = choose_meta_strategy(item, kb)
    node = (node_prefix or f"turn-{turn}") + "/ma2p"
    perception = ledger.structured("world_model", render(root, "perception_preventive_generative_inference.txt",
        item["background"], item["goal"], history_text(turns)) + "\n" + FACT_POLICY + grounding_feedback(item)
        + "\nChoose exactly one meta_strategy from this frozen catalog based on public context: "
        + json.dumps(meta["available_meta_strategies"], ensure_ascii=False),
        node + "/perception", lambda raw: perception_map(raw, meta["available_meta_strategies"]), max_tokens=cfg.max_plan_tokens,
        temperature=cfg.world_model_temperature, top_p=cfg.world_model_top_p)
    meta["selected_meta_strategy"] = perception.pop("meta_strategy")
    if not turns:
        prompt = render(root, "world_model_first_round_strategy.txt", item["background"], item["goal"])
    else:
        prompt = render(root, "world_model_refine_high_level_strategy.txt", history_text(turns), item["background"],
            item["goal"], perception["preventive"], perception["generative"], meta["selected_meta_strategy"])
    prompt += ("\nInferred state (uncertain hypotheses): " + json.dumps(perception, ensure_ascii=False)
               + "\nShared meta-strategy: " + meta["selected_meta_strategy"] + "\n" + FACT_POLICY
               + grounding_feedback(item))
    strategies = ledger.structured("world_model", prompt, node + "/strategies", strategy_map,
                                  max_tokens=cfg.max_plan_tokens, temperature=cfg.world_model_temperature,
                                  top_p=cfg.world_model_top_p)
    # Fixed Persuader and common utterance contract are the explicit adaptation;
    # released Persuadee/Judge prompts are not substituted into this baseline.
    text = ledger.structured("persuader", utterance_prompt(item, turns, cfg.max_rounds - turn + 1,
        strategies), node + "/utterance",
        lambda raw: single_text(raw, "persuader_utterance"), max_tokens=cfg.max_candidate_tokens,
        temperature=cfg.proposer_temperature, top_p=cfg.proposer_top_p)
    return {"selected_action_id": node + "/action", "selected_text": text,
            "meta_strategy": meta, "perception": perception, "strategies": strategies, "fallback_used": False,
            "selected_strategy": {"stage": turn, "strategy": strategies},
            "trace": [], "search_summary": {"world_model_prediction_count": 0, "root_actions": 1}}
