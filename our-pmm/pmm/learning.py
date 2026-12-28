"""Supervision and field-level policy credit. No Eval rewards or online evaluator."""
import math
import re

import torch
import torch.nn.functional as F

from protocol import enc, labels, stance_score
from train import objective, TAIL_CAP
DIGIT = re.compile(r'(?:^|\n)State: ([0-4])\nReply:')
ANCHOR = .25

def offsets(profile):
    """Absorb part of the training turn prior in the loss, never in the prompt."""
    hist = profile['state_counts_by_turn']
    def odds(row):
        return math.log((sum(row[3:])+1)/(sum(row[:3])+1))
    overall = odds([sum(xs) for xs in zip(*hist.values(), strict=True)])
    return {t: max(-2., min(2., .5*(odds(row)-overall))) for t, row in hist.items()}


def rps(logits, target):
    # Ranked probability score on all four cumulative ordinal boundaries.
    cdf = logits.softmax(-1).cumsum(-1)[..., :4]
    truth = torch.arange(4, device=logits.device).ge(target)
    return (cdf-truth.float()).square().mean(-1)


def state_offset(tok, ids, n, parts):
    if not parts['valid']:
        return None
    text = tok.decode(ids[n:-1], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    match = DIGIT.search(text)
    if not match:
        return None
    prefix = enc(tok, text[:match.start(1)])
    k = len(prefix)
    if (ids[n:n+k] != prefix or n+k >= len(ids)-1 or
            ids[n+k] != labels(tok)[parts['state']]):
        return None
    return k


def centered(values):
    if not values:
        return []
    v = torch.tensor(values, dtype=torch.float64)
    a = (v-v.mean())/v.std(unbiased=False).clamp_min(.2)
    return a.clamp(-2., 2.).tolist()


def credit(parts, offsets_, gold, budget, gains):
    """Return credit per field. F1 is logged only. Tied valid states never get a lexical advantage."""
    valid = [i for i, k in enumerate(offsets_) if k is not None]
    stance = [0.] * len(parts)
    for i, a in zip(valid, centered([stance_score(parts[j]['state'], gold) for j in valid]), strict=True):
        stance[i] = a
    reason = [0.] * len(parts)
    if budget:
        quality = [gains[i] - .25*min(1., max(0., parts[i]['analysis_tokens']/budget-1))
                   for i in valid]
        for i, a in zip(valid, centered(quality), strict=True):
            reason[i] = a
    syntax = centered([float(k is not None) for k in offsets_])
    return list(zip(stance, reason, syntax, strict=True))


def policy(model, tok, ids, start, k):
    seq = torch.tensor([ids], device=model.device)
    z = model(input_ids=seq, use_cache=False, logits_to_keep=len(ids)-start+1).logits[0, :-1].float()
    return -F.cross_entropy(z, seq[0, start:], reduction='none'), (z[k, labels(tok)] if k is not None else None)


def policy_loss(now, old, ref, k, advantages, budget):
    stance, reason, syntax = advantages
    # Format and KL cover the full completion. Each other objective has its own field length.
    loss = objective(now, old, ref, .2*syntax, budget+TAIL_CAP)
    def local(sub, a, cap):
        # No duplicate KL. Keep identical clipping convention to the shared objective.
        return objective(now[sub], old[sub], now[sub].detach(), a, cap)
    if k is not None:
        loss = loss + local(slice(k, k+1), stance, 1)
        if budget and k:
            loss = loss + .3*local(slice(0, k), reason, budget)
    return loss
