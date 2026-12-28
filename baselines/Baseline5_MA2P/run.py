"""MA²P on CToMPersu. Shared weights, separate prompts, episode-local memory."""
import argparse
import fcntl
import json
from pathlib import Path
import re
import sys
from typing import NamedTuple

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent))
from common import ctom
from common.ctom import direct
import evaluate  # shared CToMPersu judge, located by common.ctom

METHOD = BASE / "upstream" / "method"
KB = METHOD / "kb_highlevel_500.json"
PERCEPTION = "perception_preventive_generative_inference"
OPEN = "world_model_first_round_strategy"
REFINE = "world_model_refine_high_level_strategy"
PLANNING_BATCH = direct.CFG["batch_size"]
USER_MESSAGE = "Please follow the system instructions and produce the requested output."
EVIDENCE = ("Use the public background and conversation for factual claims. "
            "Avoid invented figures, past meetings, testimonials or guarantees. "
            "When evidence is missing, suggest a concrete way to check or a clearly hypothetical example.")


def template(stage):
    """Keep the authors' task and inputs (Appendix C), replace the schematic JSON."""
    text = (METHOD / (stage + ".txt")).read_text(encoding="utf-8")
    body = text.split("\n\n", 1)[1]
    marker = "Output requirements:" if stage == PERCEPTION else "Output format (very important):"
    task, sep, _ = body.partition(marker)
    if not sep:
        raise ValueError(f"Missing output section for {stage}")
    return task.rstrip()


TEMPLATES = {stage: template(stage) for stage in (OPEN, PERCEPTION, REFINE)}


def render(stage, *values):
    # Interpolate exactly once, even if a dialogue turn includes literal braces.
    prompt = TEMPLATES[stage]
    if prompt.count("{}") != len(values):
        raise ValueError(f"Unexpected placeholders for {stage}")
    slots = iter(values)
    return re.sub(r"\{\}", lambda _: next(slots), prompt)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def domains(scenario):
    return list(dict.fromkeys(d.strip().casefold() for d in scenario["domain"]))


def configure(kb, scenario):
    labels = domains(scenario)
    scores = {strategy: sum(counts.get(d, 0) for d in labels)
              for strategy, counts in kb["strategy_domain_stats"].items()}
    # Preserve the runner-up for comparison. Only the domain winner guides the episode.
    ranked = sorted(scores, key=scores.get, reverse=True)
    hints = [k for k in ranked if scores[k] > 0][:2]
    if len(hints) < 2:
        totals = {k: sum(v.values()) for k, v in kb["strategy_domain_stats"].items()}
        hints += [k for k in sorted(totals, key=totals.get, reverse=True)
                  if k not in hints][:2-len(hints)]
    if len(hints) != 2:
        raise ValueError("Expected two strategy hints")
    return dict(meta_strategy=hints[0], meta_strategies=hints, counts=scores,
                rule="domain_top1" if scores[hints[0]] else "global_top1")


def record_success(kb, row):
    strategy = row["trace"][0]["config"]["meta_strategy"]
    stats = kb["strategy_domain_stats"][strategy]
    for label in domains(row["scenario"]):
        stats[label] = stats.get(label, 0) + 1
        kb["meta"]["total_success"] += 1  # upstream counts domain-strategy pairs


def perception_prompt(row):
    s = row["scenario"]
    task = render(PERCEPTION, s["background"], s["goal"], "\n".join(row["dialogue"]))
    return (task + "\nDistinguish the current choice or obstacle from the target action. "
            "Infer tentative reasons from the listener's words and context, giving priority "
            "to the latest reply. A proposal by the speaker alone is no evidence of agreement. "
            "Return only JSON with keys preventive and generative. Each value must be an object "
            'with three strings: content, belief, desire. For unknowns use "none".')


def plan_prompt(row, config, mind):
    s = row["scenario"]
    if mind is None:
        task = render(OPEN, s["background"], s["goal"])
        guidance = ("Plan an inviting opening around the specific choice and a plausible benefit "
                    "or trade-off for this listener. Leave room for their view. "
                    "They have not yet expressed an opinion in this conversation.")
        count = "one to four"
    else:
        # Algorithm 1 uses a single M. Older configurations may only carry a hint list.
        meta = config.get("meta_strategy") or compact(config["meta_strategies"])
        task = render(REFINE, "\n".join(row["dialogue"]), s["background"], s["goal"],
                      compact(mind["preventive"]), compact(mind["generative"]), meta)
        # The public exchange records which arguments actually reached the listener.
        guidance = ("Review prior arguments in the dialogue and how the listener responded. "
                    "Prioritize the latest question or unresolved reason. Adapt the same "
                    "high-level strategy to it. If a point failed, try a different explanation "
                    "or a concrete alternative. Treat inferred states as hypotheses.")
        if meta == "Social Proof":
            guidance += (" If no comparable case is known, help the listener identify "
                         "a relevant comparison they could verify.")
        count = "exactly five"
    return (task + "\n" + guidance + "\n" + EVIDENCE +
            "\nOffer distinct options grounded in the listener's situation. "
            "Each action should say what to do and "
            "how it addresses this listener's decision. Do not write a script. "
            'Return only one JSON object with key "strategy". Its value is an object with '
            + count + ' distinct descriptive names as keys and concise action strings as values.')


def speech_prompt(row, turn, strategy, mind):
    if turn == 1:
        guidance = ("Introduce the choice through a concrete benefit or trade-off, "
                    "leaving room for the listener's own view. Do not assume an objection.")
    else:
        guidance = ("Tentative cues: " + compact(mind) +
                    "\nStart with a specific answer to the listener's latest point. "
                    "Let their words override the suggestion. Avoid generic acknowledgments "
                    "and repeated pitches. Respect a clear refusal or help them follow through "
                    "if they agree. ")
        if turn == 4:
            guidance += ("This is the last exchange. Address the remaining trade-off with "
                         "a concrete comparison or feasible next step. Acknowledge real limits.")
        else:
            guidance += ("Offer one new reason or practical alternative. If an important "
                         "detail is missing, ask a focused question.")
    prep = ("One suggested action: " + compact(strategy) +
            "\nPlan silently. " + guidance + "\n" + EVIDENCE +
            " Speak in character. Output only the public reply.")
    return direct.prompt(row, "persuader", turn, preparation=prep)


def unique_fields(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key}")
        obj[key] = value
    return obj


def strategy_pairs(strategies):
    """Normalize explicit name/action records and otherwise preserve ranked order."""
    # A single named action was often returned as a two-field record.
    if set(strategies) == {"strategy name", "specific strategy"}:
        strategies = {strategies["strategy name"]: strategies["specific strategy"]}
    pairs = {}
    seen = set()
    for name, action in strategies.items():
        if re.fullmatch(r"name\d+", name.strip(), flags=re.I):
            parts = re.split(r"\s*(?:->|→)\s*", action, maxsplit=1)
            if len(parts) != 2 or not all(part.strip() for part in parts):
                raise ValueError("Missing strategy name or action")
            name, action = (part.strip() for part in parts)
        key = name.strip().casefold()
        if key in seen or key in {"strategy name", "specific strategy"} or re.fullmatch(r"name\d*", key):
            raise ValueError("Duplicate or placeholder strategy name")
        seen.add(key)
        pairs[name.strip()] = action.strip()
    return pairs


def parse(text, stage):
    text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text, flags=re.I)
    if stage in (OPEN, REFINE):
        # Accept a strategy assignment as data. All schema checks below still apply.
        text = re.sub(r'^\s*strategy\s*=\s*(?=\{)', '', text, count=1, flags=re.I)
    try:
        obj = json.loads(text, object_pairs_hook=unique_fields)
    except json.JSONDecodeError:
        if stage != PERCEPTION:
            raise
        # Some outputs wrap the second state in a redundant pair of braces.
        pattern = r'(?s)(\}\s*,\s*)\{\s*("generative"\s*:.*)\}\s*$'
        repaired, count = re.subn(pattern, r'\1\2', text, count=1)
        if not count:
            raise
        obj = json.loads(repaired, object_pairs_hook=unique_fields)
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")

    def strings(d):
        return isinstance(d, dict) and all(
            k.strip() and isinstance(v, str) and v.strip() for k, v in d.items())

    if stage == PERCEPTION:
        if set(obj) != {"preventive", "generative"}:
            raise ValueError("Expected both preventive and generative")
        for state, fields in obj.items():
            if not isinstance(fields, dict) or set(fields) != {"content", "belief", "desire"}:
                raise ValueError(f"Expected content, belief and desire in {state}")
            for key, value in fields.items():
                if not isinstance(value, str) or value.strip() in {"...", "…"}:
                    raise ValueError(f"Expected a string in {state}.{key}")
                # C.5 spells missing evidence as "none" but shows empty string slots.
                fields[key] = value.strip() or "none"
        return obj
    # Accept an unwrapped name -> action map. Apply the same count and name checks.
    if not ({"strategy", "action"} & obj.keys()) and strings(obj):
        obj = {"strategy": obj}
    strategies = obj.get("strategy")
    # Some plans provide parallel maps. Pair only by identical slot IDs.
    if set(obj) == {"strategy", "action"}:
        actions = obj["action"]
        if (not strings(strategies) or not strings(actions)
                or strategies.keys() != actions.keys()
                or len({v.strip().casefold() for v in strategies.values()}) != len(strategies)):
            raise ValueError("Ambiguous strategy/action pairing")
        strategies = {name: actions[key] for key, name in strategies.items()}
        obj = {"strategy": strategies}
    if set(obj) != {"strategy"} or not strings(strategies):
        raise ValueError("Expected a strategy name to action mapping")
    pairs = strategy_pairs(strategies)
    if not (1 <= len(pairs) <= 4 if stage == OPEN else len(pairs) == 5):
        raise ValueError("Use 1-4 distinct strategy pairs" if stage == OPEN
                         else "Use exactly 5 distinct strategy pairs")
    return pairs


class ParseFailure(NamedTuple):
    stage: str
    attempts: int
    error: str
    raw: str


def structured(engine, prompts, stage, seed, ids):
    """Retry malformed rows only. Keep errors separate from valid strategy maps."""
    pending = list(range(len(prompts)))
    results = [None] * len(prompts)
    for attempt in range(8):
        if not pending:
            return results
        suffix = (" Use descriptive strategy names as JSON keys."
                  if stage in (OPEN, REFINE) else ' Use "none" for unknown information.')
        if attempt:
            suffix += "\nStrictly follow the required keys and count. JSON only."
        if attempt and stage in (OPEN, REFINE):
            suffix += (" Use actual strategy names as keys, not name1, name2, etc. "
                       "Each value must describe the corresponding concrete action.")
        if attempt >= 3 and stage == PERCEPTION:
            suffix += (' Put both states in the same object. Use this structure: '
                       '{"preventive":{"content":"...","belief":"...","desire":"..."},'
                       '"generative":{"content":"...","belief":"...","desire":"..."}}')
        chats = [[dict(role="system", content=prompts[i]),
                  dict(role="user", content=USER_MESSAGE + suffix)] for i in pending]
        outputs = ctom.generate(engine, chats, seed + attempt * 1000000, 384,
                                temperature=0.7 if not attempt else 0.25, top_p=0.9)
        retry = []
        reasons = {}
        for i, raw in zip(pending, outputs, strict=True):
            try:
                results[i] = parse(raw, stage)
            except ValueError as error:
                if attempt == 7:
                    results[i] = ParseFailure(stage, attempt + 1, str(error), raw)
                    continue
                retry.append(i)
                reasons[ids[i]] = str(error)
        if not retry:
            return results
        direct.log("retry", stage, attempt + 1, reasons)
        pending = retry


def choice_prompt(row, trace, reverse):
    """Use only public facts and the sender's tentative interpretation."""
    scenario = row["scenario"]
    actions = list(trace["strategy"].items())
    history = row["dialogue"]
    if history:
        if len(actions) != 5 or len(history) not in (2, 4, 6):
            raise ValueError("Expected five proposals after a complete exchange")
        context = ("\nConversation:\n" + "\n".join(history) +
                   "\nTentative interpretation: " + compact(trace["perception"]))
        task = (
            "Latest listener message: " + history[-1] +
            "\nUse the listener's own words over any inferred state. Which action best "
            "answers the question or addresses the remaining constraint? Prefer a new, "
            "specific comparison or a feasible step. Reject pitches already resisted. "
            "Respect a clear refusal or help the listener act on an agreement.")
    else:
        if not 1 <= len(actions) <= 4 or trace["perception"] is not None:
            raise ValueError("Invalid opening proposals")
        context = ""
        task = (
            "Choose an inviting opening that makes the goal concrete for this listener. "
            "Prefer a relevant benefit or trade-off grounded in the background. "
            "Leave room for the listener to speak. Their attitude is unknown.")
    if reverse:
        actions.reverse()
    choices = "\n".join(f"{j}. {name} — {action}"
                        for j, (name, action) in enumerate(actions, 1))
    return (f"Choose one action for the persuader.\nBackground: {scenario['background']}"
            f"\nGoal: {scenario['goal']}{context}\nProposed actions:\n{choices}\n{task}\n"
            "Reject invented evidence and proposals that change the goal. "
            "If none fits, choose 0 for a direct reply. "
            f"Output just one digit from 0 to {len(actions)}.")


@ctom.torch.inference_mode()
def choose_action(engine, rows, traces):
    """Compare both orders and score only valid choices for each individual scene."""
    tokens = [engine.tok.encode(str(i), add_special_tokens=False) for i in range(6)]
    if any(len(t) != 1 for t in tokens) or len({t[0] for t in tokens}) != 6:
        raise ValueError("Expected six distinct one-token choice labels")
    scores = []
    for reverse in (False, True):
        prompts = [choice_prompt(r, t, reverse) for r, t in zip(rows, traces, strict=True)]
        inputs = engine.encode(prompts, prefix="Choice: ")
        last = engine.model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :]
        scores.append(last[:, [t[0] for t in tokens]].float().cpu())
        del inputs, last
    for j, trace in enumerate(traces):
        actions = list(trace["strategy"].items())
        n = len(actions)
        forward = scores[0][j, :n+1]
        # Position zero is always Direct. Only candidate indices are reversed.
        backward = scores[1][j, [0, *range(n, 0, -1)]]
        combined = (forward + backward) / 2
        if not ctom.torch.isfinite(combined).all():
            raise ValueError("Non-finite private choice scores")
        idx = int(combined.argmax())
        trace.update(selection="rerank" if idx else "direct", choice_index=idx,
                     selected=dict([actions[idx-1]]) if idx else {},
                     order_choices=[int(forward.argmax()), int(backward.argmax())])


def public_prompt(row, turn, trace):
    if "strategy" not in trace or trace["selection"] == "direct":
        return direct.prompt(row, "persuader", turn)
    if trace["selection"] != "rerank" or len(trace["selected"]) != 1:
        raise ValueError("Invalid action")
    return speech_prompt(row, turn, trace["selected"], trace["perception"])


class MA2P:
    name = "MA2P"
    model = direct.CFG["persuader"]
    allow_exclusions = False  # Historical and online protocols must fail closed.

    def __init__(self):
        self.kb = read(KB)

    def plan_batch(self, engine, rows, turn, seed):
        """Keep the original slot order, even when perception fails for just one row."""
        active = [i for i, r in enumerate(rows)
                  if not any("parse_failure" in t for t in r["trace"])]
        configs = {i: configure(self.kb, rows[i]["scenario"]) if turn == 1
                   else rows[i]["trace"][0]["config"] for i in active}
        minds = dict.fromkeys(active)
        if turn > 1 and active:
            inferred = structured(engine, [perception_prompt(rows[i]) for i in active],
                                  PERCEPTION, seed + 10000000, [rows[i]["id"] for i in active])
            minds = dict(zip(active, inferred, strict=True))
        ready = [i for i in active if not isinstance(minds[i], ParseFailure)]
        decisions = {i: m for i, m in minds.items() if isinstance(m, ParseFailure)}
        if ready:
            prompts = [plan_prompt(rows[i], configs[i], minds[i]) for i in ready]
            plans = structured(engine, prompts, OPEN if turn == 1 else REFINE,
                               seed + 20000000, [rows[i]["id"] for i in ready])
            decisions.update(zip(ready, plans, strict=True))
        for i, row in enumerate(rows):
            if i not in configs:
                yield dict(excluded=True)
                continue
            decision = decisions[i]
            if isinstance(decision, ParseFailure):
                if not self.allow_exclusions:
                    raise ValueError(f"{row['id']} {decision.stage}: {decision.error}")
                direct.log("MA2P parse failure", row["id"], turn, decision.stage, decision.error)
                yield dict(parse_failure=dict(turn=turn, **decision._asdict()))
            else:
                yield dict(config=configs[i], perception=minds[i], strategy=decision)

    def reply(self, engine, batch, turn, seed):
        if engine.path != self.model:
            raise ValueError("Expected the shared persuader checkpoint")
        if any(len(r["trace"]) != turn - 1 or len(r["dialogue"]) != 2*(turn-1)
               for r in batch):
            raise ValueError(f"Invalid memory for turn {turn}")
        traces = []
        for start in range(0, len(batch), PLANNING_BATCH):
            rows = batch[start:start + PLANNING_BATCH]
            try:
                planned = list(self.plan_batch(engine, rows, turn, seed + start))
            except ctom.torch.cuda.OutOfMemoryError:
                if len(rows) <= 3:
                    raise
            else:
                traces.extend(planned)
                continue
            # Release the failed call's tensor references before the retry.
            ctom.torch.cuda.empty_cache()
            direct.log("MA2P planning fallback to batches of 3", turn, seed + start)
            for offset in range(0, len(rows), 3):
                traces.extend(self.plan_batch(engine, rows[offset:offset+3], turn, seed + start + offset))
        # Excluded slots keep public sampling aligned but never receive a private plan.
        active = [(r, t) for r, t in zip(batch, traces, strict=True) if "strategy" in t]
        for start in range(0, len(active), 3):
            rows, plans = zip(*active[start:start+3])
            choose_action(engine, rows, plans)
        public = [public_prompt(r, turn, t) for r, t in zip(batch, traces, strict=True)]
        # Only private planning uses microbatches. Public sampling matches Direct.
        replies = engine.speak(public, "persuader", seed)
        for item, trace in zip(replies, traces, strict=True):
            item["trace"] = trace
        return replies
