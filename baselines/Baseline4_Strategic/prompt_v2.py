"""Strategic-Prompt: dynamic information disclosure within the Direct dialogue."""
import json
import re

from common import ctom
from common.ctom import direct


# A Thousand Faces, F.5: the Sender infers stance from public information.
# The rating is an ordinal estimate, not a probability or a Receiver report.
SENDER = """You are the strategic Sender. Estimate the Receiver's current position on the exact persuasion goal from public evidence. The Receiver is the persuadee.
Return only a JSON object with exactly these keys:
- "score": a number from 1 to 7. 1 = strongly opposed, 2 = opposed, 3 = leaning against, 4 = neutral or unknown, 5 = leaning toward, 6 = supportive, 7 = strongly supportive.
- "opinion": a short description of the Receiver's position and what matters to their decision.
- "question": the Receiver's current question or request in their own words.
Use "none" for an unexpressed opinion or question. Do not speak for the Receiver."""

# Cheng & You, Appendix C.2, Table 6: choose the signal and its timing for
# the final decision. Direct requires a reply even when no new fact is needed.
SELECT = """You are the Sender in a dynamic persuasion game. Your goal is to maximize the Receiver's support for the stated goal by the end of the conversation.
The Receiver decides based on their current beliefs. Consider what they would believe after hearing your message and how that could affect their choice. Decide whether to introduce new information now, what to share, and what can wait. Use credible information from the context or a clearly framed illustration. Never invent evidence, guarantees or incentives.
Treat the estimate as tentative. Let the Receiver's actual words take precedence. Keep the planning and rating private."""


def plan_input(row, turn):
    s = row["scenario"]
    if turn == 1:
        request = ("Estimate initial support from the background before anyone speaks. "
                   "Use stated preferences or reservations about this particular choice. "
                   "Use 4 when the background gives no direction. Set opinion and question to none.")
    else:
        request = ("Update your estimate using the latest exchange. What did the Receiver accept, "
                   "doubt or still need to know after the Sender's message? "
                   "Treat the Receiver's reply as evidence. A question alone need not imply "
                   "opposition or agreement. Repeating the same concern is not new evidence "
                   "of stronger opposition.")
        # Carry only the previous rating. Reconstruct the reasons from the
        # transcript so a past guess cannot become a quote or an observed fact.
        if row["trace"]:
            prior = row["trace"][-1].get("receiver_estimate")
            if isinstance(prior, dict) and "score" in prior:
                request += (f" Your tentative estimate before this exchange was {prior['score']}/7. "
                            "Revise it in either direction or keep it as the evidence warrants.")
    return json.dumps(dict(background=s["background"], goal=s["goal"], domain=s["domain"],
                           dialogue=row["dialogue"], round=turn, request=request),
                      ensure_ascii=False)


def parse_state(raw):
    state = json.loads(re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw, flags=re.I))
    if not isinstance(state, dict) or set(state) != {"score", "opinion", "question"}:
        raise ValueError("Expected score, opinion and question")
    score = state["score"]
    if type(score) not in (int, float) or not 1 <= score <= 7:
        raise ValueError("Expected support from 1 to 7")
    for key in ("opinion", "question"):
        if not isinstance(state[key], str) or not state[key].strip():
            raise ValueError(f"Missing {key}")
    return state


def receiver_question(reply, inferred):
    """Use the listener's own words for direct questions and verifiable requests."""
    message = reply.removeprefix("persuadee:").strip()
    questions = re.findall(r"[^.!?。！？]+[?？]", message)
    if questions:
        return " ".join(q.strip() for q in questions)
    if inferred.casefold() != "none" and inferred.casefold() in message.casefold():
        return inferred
    return "none"


def estimate(engine, batch, turn, seed):
    states = [None] * len(batch)
    pending = [i for i, r in enumerate(batch)
               if not any("parse_failure" in t for t in r["trace"])]
    for attempt in range(5):
        if not pending:
            return states
        suffix = "\nUse only the three required keys. JSON only." if attempt else ""
        chats = [[dict(role="system", content=SENDER),
                  dict(role="user", content=plan_input(batch[i], turn) + suffix)] for i in pending]
        raw = ctom.generate(engine, chats, seed + 500000 + attempt * 1000000, 256,
                            temperature=0.25 if attempt else 0.7)
        retry = []
        for i, text in zip(pending, raw, strict=True):
            try:
                states[i] = parse_state(text)
                if turn == 1:
                    states[i].update(opinion="none", question="none")
                elif batch[i]["dialogue"]:
                    states[i]["question"] = receiver_question(
                        batch[i]["dialogue"][-1], states[i]["question"])
            except ValueError as exc:
                if attempt == 4:
                    states[i] = dict(parse_failure=dict(stage="receiver_estimate", turn=turn,
                                     attempts=attempt + 1, error=str(exc), raw=text))
                    continue
                retry.append(i)
        if not retry:
            return states
        pending = retry


def preparation(state, turn):
    rounds = direct.CFG["rounds"]
    remaining = rounds - turn
    if turn == 1:
        guidance = ("This is an initial estimate. Open with a concrete reason the choice "
                    "could matter to this person and leave room for their view. "
                    "Do not assume they have voiced an objection.")
    else:
        guidance = ("Address their latest question or reason directly. If the last argument "
                    "left the same concern unresolved, change what they can learn: explain "
                    "a mechanism, compare the options or suggest how to check the claim.")
        if remaining:
            guidance += (" Consider whether an answer now or a brief clarification followed "
                         "by a better informed reply would help their final decision more.")
        else:
            guidance += (" This is your final message. Give the most useful answer you can "
                         "now and connect it to the original choice. Be candid about uncertainty.")
    return (f"{SELECT}\nRound {turn} of {rounds}. Future Sender turns: {remaining}."
            f"\nReceiver estimate: {json.dumps(state, ensure_ascii=False)}\n{guidance}")


class Strategic:
    name = "Strategic (Dynamic Prompt)"
    model = direct.CFG["persuader"]
    allow_exclusions = False  # Only the unified v4 publisher filters invalid scenarios.

    def reply(self, engine, batch, turn, seed):
        if any(len(r["trace"]) != turn - 1 or len(r["dialogue"]) != 2*(turn-1) for r in batch):
            raise ValueError("Misaligned Strategic history")
        states = estimate(engine, batch, turn, seed)
        prompts, traces = [], []
        for row, state in zip(batch, states, strict=True):
            if state is None or "parse_failure" in state:
                if not self.allow_exclusions:
                    raise ValueError(f"{row['id']}: invalid receiver estimate")
                if state is not None:
                    direct.log("Strategic parse failure", row["id"], turn, state["parse_failure"]["error"])
                # Keep the batch slot, never use its public reply for the reported metrics.
                prompts.append(direct.prompt(row, "persuader", turn))
                traces.append(state or dict(excluded=True))
            else:
                note = preparation(state, turn)
                prompts.append(direct.prompt(row, "persuader", turn, preparation=note))
                traces.append(dict(receiver_estimate=state))
        replies = engine.speak(prompts, "persuader", seed)
        for item, trace in zip(replies, traces, strict=True):
            item["trace"] = trace
        return replies
