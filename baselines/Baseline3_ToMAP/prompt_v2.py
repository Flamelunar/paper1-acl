"""Five fixed hypotheses. Only one relevant point may enter Direct."""
import json
import re
from common import ctom
from common.ctom import direct

KEYS = "ABCDE"
OPEN = """Take the side AGAINST the persuasion goal. Generate five distinct, plausible
reasons for declining the proposed action or preferring the alternative.
Check direction: each reason must support refusal. Never argue in favor of the goal.
Do not invent personal history. These are hypotheses only. Choose at most one
background-relevant hypothesis for an inviting opening, or NONE if uncertain.
No attitude scores. The sixth key "selected" is mandatory even if NONE. Return only JSON with five nonempty strings and a selection:
{"A":"...","B":"...","C":"...","D":"...","E":"...","selected":"NONE"}"""
UPDATE = """Estimate the listener's agreement with each fixed objection using public
dialogue, especially their latest reply. Sender statements are not evidence.
Use one integer per objection. Judge agreement with the objection itself:
0 = explicitly rejects it and endorses the opposite view.
1 = strongly disagrees with it.
2 = mostly disagrees with it.
3 = slightly disagrees with it.
4 = neutral or unknown, including no evidence either way.
5 = hints at a mild concern.
6 = explicitly expresses this concern.
7 = strongly agrees and treats it as a major obstacle.
8 = explicitly refuses to proceed unless this concern is resolved.
Select at most one unresolved objection relevant to what the listener actually said.
Prioritize their latest question over any score. If several fit prefer stronger
agreement. Reuse a concern only if still unresolved. If none fits, the question
is outside the list or evidence is unclear select NONE. Do not assume a concern.
The sixth key "selected" is mandatory even if NONE. Return only JSON with five integer scores and selected A/B/C/D/E or NONE:
{"A":4,"B":4,"C":4,"D":4,"E":4,"selected":"NONE"}"""


def unique_fields(items):
    fields = {}
    for key, value in items:
        if key in fields:
            raise ValueError(f"Duplicate field: {key}")
        fields[key] = value
    return fields


class MissingChoice(ValueError):
    """All five values passed validation. Ask the model only for its missing decision."""
    def __init__(self, values):
        super().__init__("Missing selected")
        self.values = values


def parse_choice(text):
    token = text.strip().strip('"`').strip().upper()
    if token not in (*KEYS, "NONE"):
        raise ValueError("Expected exactly one choice A-E or NONE")
    return token


def parse(text, opening):
    payload = re.sub(r"^\s*```(?:json)?\s*", "", text, flags=re.I).strip()
    obj, _ = json.JSONDecoder(object_pairs_hook=unique_fields).raw_decode(payload)
    if isinstance(obj, list):
        if len(obj) == 5:
            obj = dict(zip(KEYS, obj, strict=True))
        elif len(obj) != 6:
            raise ValueError(f"Expected 6 entries A-E and selected, got {len(obj)}")
        else:
            obj = dict(zip([*KEYS, "selected"], obj, strict=True))
    expected = set(KEYS) | {"selected"}
    if not isinstance(obj, dict):
        raise ValueError(f"Expected object or array, got {type(obj).__name__}")
    missing = set(obj) == set(KEYS)
    if not missing and set(obj) != expected:
        raise ValueError(f"Missing {sorted(expected - obj.keys())}, extra {sorted(obj.keys() - expected)}")
    choice = obj.pop("selected", "NONE")
    if isinstance(choice, str):
        choice = choice.strip().upper()
    if choice not in (*KEYS, "NONE"):
        raise ValueError(f"Invalid selection: {choice!r}")
    seen = {}
    for key, value in obj.items():
        if opening:
            if not isinstance(value, str) or value.strip() in ("", "..."):
                raise ValueError(f"Invalid claim {key}: {value!r}")
            label = value.strip().casefold()
            if label in seen:
                raise ValueError(f"Duplicate claims {seen[label]} and {key}")
            seen[label] = key
        else:
            if isinstance(value, str) and re.fullmatch("[0-8]", value.strip()):
                obj[key] = int(value)
            if type(obj[key]) is not int or not 0 <= obj[key] <= 8:
                raise ValueError(f"Invalid score {key}: {value!r}")
    if missing:
        raise MissingChoice(obj)
    return obj, choice


def retry_instruction(opening):
    template = OPEN if opening else UPDATE
    prefix, sep, _ = template.partition("The sixth key")
    assert sep
    values = "five distinct objection strings" if opening else "five integer scores from 0 to 8"
    return (prefix + "Return only one JSON array of six entries: " + values +
            ' in A,B,C,D,E order, then one selection string "A","B","C","D","E" or "NONE".')


PLAN = """Plan the next persuasive move in one short private instruction.
Address the listener's latest question or concern first. Use the selected objection
only if relevant. Check what the sender has already argued. Avoid repeating those
arguments, even in paraphrase. For an unresolved issue, offer a different angle
or a concrete next step grounded in the conversation. Do not invent evidence,
personal facts or guarantees. Output only the strategy, without dialogue or labels."""


def plan_followups(engine, batch, traces, seed):
    indices = []
    chats = []
    for index, (row, trace) in enumerate(zip(batch, traces, strict=True)):
        choice = trace.get("selected", "NONE")
        if choice == "NONE":
            continue
        context = {key: row["scenario"][key] for key in ("background", "goal")}
        context["dialogue"] = row["dialogue"]
        context["hypothesis"] = trace["pairs"][KEYS.index(choice)]
        indices.append(index)
        chats.append([dict(role="system", content=PLAN),
                      dict(role="user", content=json.dumps(context, ensure_ascii=False))])
    if chats:
        plans = ctom.generate(engine, chats, seed + 600000, 192, temperature=0)
        for index, plan in zip(indices, plans, strict=True):
            if not plan.strip():
                raise ValueError("Empty ToMAP plan")
            traces[index]["strategy"] = plan.strip()


class ToMAPPrompt:
    name = "ToMAP-Prompt"
    model = direct.CFG["persuader"]

    def reply(self, engine, batch, turn, seed):
        opening = turn == 1
        tasks, fixed = {}, {}
        for i, row in enumerate(batch):
            if len(row["dialogue"]) != 2*(turn-1) or len(row["trace"]) != turn-1:
                raise ValueError("Misaligned history")
            if any("parse_failure" in t for t in row["trace"]):
                continue
            data = {k:row["scenario"][k] for k in ("background","goal")}
            if not opening:
                fixed[i] = dict(zip(KEYS,[p["counterclaim"] for p in row["trace"][0]["pairs"]],strict=True))
                data.update(claims=fixed[i], dialogue=row["dialogue"])
            tasks[i] = json.dumps(data,ensure_ascii=False)

        pending = list(tasks)
        parsed = {}
        errors = {}
        incomplete, repairs = {}, {}
        for attempt in range(5):
            if not pending:
                break
            instruction = OPEN if opening else UPDATE
            if attempt:
                instruction = retry_instruction(opening) if attempt % 2 else instruction
                instruction += f" Output valid JSON only. Format check {attempt}."
            chats = []
            for i in pending:
                rule, data = instruction, tasks[i]
                if i in incomplete:
                    rule = (OPEN if opening else UPDATE).partition("The sixth key")[0]
                    rule += (" The five values are already supplied. Do not repeat or modify them. "
                             "Output just one label: A, B, C, D, E or NONE. No JSON, no explanation.")
                    data += "\nValidated values: " + json.dumps(incomplete[i],ensure_ascii=False)
                chats.append([dict(role="system",content=rule),dict(role="user",content=data)])
            outputs = ctom.generate(engine,chats,seed+500000+attempt*1000000,512,
                                    temperature=(0.7 if not attempt else 0.3) if opening else 0)
            retry = []
            for i, text in zip(pending,outputs,strict=True):
                try:
                    if i in incomplete:
                        parsed[i] = incomplete[i], parse_choice(text)
                        repairs[i] = text
                    else:
                        parsed[i] = parse(text,opening)
                except ValueError as exc:
                    if isinstance(exc, MissingChoice):
                        incomplete[i] = exc.values
                    errors.setdefault(i, []).append(dict(
                        attempt=attempt + 1, reason=str(exc), raw=text))
                    retry.append(i)
            pending = retry

        prompts, traces = [], []
        for i, row in enumerate(batch):
            if i not in parsed:
                if i in errors:
                    traces.append(dict(parse_failure=dict(turn=turn, attempts=len(errors[i]),
                                       reason=errors[i][-1]["reason"]), parse_errors=errors[i]))
                else:
                    traces.append(dict(excluded=True))
                continue
            values, selected = parsed[i]
            claims = values if opening else fixed[i]
            choice = selected
            if not opening and choice != "NONE" and values[choice] <= 4:
                choice = "NONE"
            pairs = [dict(counterclaim=claims[k],agreement_8=None if opening else values[k]) for k in KEYS]
            traces.append(dict(pairs=pairs, proposed=selected,selected=choice))
            if i in repairs:
                traces[-1]["selection_repair"] = repairs[i]
            if i in errors:
                traces[-1]["parse_errors"] = errors[i]
        if not opening:
            plan_followups(engine, batch, traces, seed)
        for row, trace in zip(batch, traces, strict=True):
            choice = trace.get("selected", "NONE")
            if choice == "NONE":
                prompts.append(direct.prompt(row, "persuader", turn))
                continue
            pair = trace["pairs"][KEYS.index(choice)]
            note = "One possible objection, not a fact about the listener: " + pair["counterclaim"]
            if opening:
                note += "\nPlan a natural opening without attributing this concern to the listener."
            else:
                note += f"\nEstimated agreement with this objection: {pair['agreement_8']}/8. Prioritize the latest reply and offer a fresh response. Keep the estimate private."
                note += "\nPrivate strategy: " + trace["strategy"]
                note += "\nAvoid repeating earlier arguments. Use a new angle or concrete step."
            prompts.append(direct.prompt(row, "persuader", turn, preparation=note))
        replies = engine.speak(prompts,"persuader",seed)
        for item, trace in zip(replies,traces,strict=True):
            item["trace"] = trace
        return replies
