"""Three matched proposals. Each gets one continuation per depth, as in PMM."""
from dataclasses import dataclass
import math

from corpus import public


@dataclass(frozen=True)
class Config:
    mode: str = 'greedy'
    depth: int = 3
    discount: float = .5
    temperature: float = 1.
    min_spread: float = .05
    width: int = 3
    plan: bool = True
    wm_scenes: int = 1


def value(p):
    if len(p) != 5 or not all(math.isfinite(x) and x >= 0 for x in p) or abs(sum(p)-1)>1e-4:
        raise ValueError('Invalid state probabilities')
    # Smoothed log odds plus a small ordinal term to distinguish objection and commitment.
    return math.log((sum(p[3:])+.01)/(sum(p[:3])+.01)) + .15*sum(i*x for i,x in enumerate(p))/4


def choose(layers, cfg):
    # Only compare equal depths. Common turn shifts cancel within a layer.
    scores = [0.] * cfg.width
    first = None
    for d, layer in enumerate(layers):
        vals = [value(p) for p in layer]
        center = sum(vals)/cfg.width
        for j, v in enumerate(vals):
            scores[j] += cfg.discount**d * max(-1., min(1., v-center))
        if d == 0:
            first = list(scores)
    def best(xs):
        # On uncertain comparisons keep the original Direct candidate.
        return 0 if max(xs)-xs[0] <= cfg.min_spread else max(range(cfg.width), key=xs.__getitem__)
    return best(scores), best(first), scores


def select(actor, rows, turn, seed, cfg):
    if turn not in range(1,5) or any(len(r['dialogue']) != 2*(turn-1) for r in rows):
        raise ValueError('Observed history mismatch')
    if cfg.mode not in ('direct', 'plan', 'greedy', 'tree','self') or cfg.depth not in range(1,5) or cfg.width not in range(1,5):
        raise ValueError(cfg)
    scenarios = [public(r['scenario']) for r in rows]
    histories = [list(r['dialogue']) for r in rows]
    roots = actor.roots(scenarios, histories, turn, seed)
    n = len(rows)
    if len(roots) != n or any(len(row)!=cfg.width for row in roots):
        raise RuntimeError('Expected matching complete root proposals')
    if cfg.mode=='self':
        return actor.rank(rows,roots,seed)
    if cfg.width==1 or cfg.mode in ('direct', 'plan'):
        j = int(cfg.mode=='plan')
        return [dict(**row[j], trace=dict(mode=cfg.mode, selected=j,
                                          branches=[dict(action=x['utterance']) for x in row])) for row in roots]
    depth = min(cfg.depth if cfg.mode == 'tree' else 1, 5-turn)
    layers = [[] for _ in rows]
    traces = [[[] for _ in range(cfg.width)] for _ in rows]
    active = list(range(n))
    sims = {(i,j): [] for i in active for j in range(cfg.width)}
    for d in range(depth):
        keys = [(i,j) for i in active for j in range(cfg.width)]
        if not keys:
            break
        if not d:
            drafts = [roots[i][j] for i,j in keys]
        else:
            drafts = actor.continue_paths([(scenarios[i], histories[i], sims[i,j]) for i,j in keys],
                                          turn+d, seed+100000*d)
        reqs = [dict(scenario=scenarios[i], history=histories[i], simulated=sims[i,j],
                     action=a['utterance']) for (i,j),a in zip(keys, drafts, strict=True)]
        probs = actor.predict(reqs)
        for (i,j), req, p in zip(keys, reqs, probs, strict=True):
            traces[i][j].append(dict(action=req['action'], p=p, immediate=value(p)))
        for i in active:
            layers[i].append([path[-1]['p'] for path in traces[i]])
        if d+1 == depth:
            break
        replies = actor.simulate(list(zip(reqs, probs, strict=True)))
        failed = set()
        for (i,j), req, reply in zip(keys, reqs, replies, strict=True):
            if not reply.strip():
                failed.add(i)
                continue
            text = 'persuadee: '+reply.strip()
            traces[i][j][-1]['simulated_reply'] = text
            sims[i,j] = sims[i,j] + [req['action'], text]
        # A missing reply terminates lookahead for the entire sibling set.
        active = [i for i in active if i not in failed]
    result = []
    for i in range(n):
        j, greedy, values = choose(layers[i], cfg)
        branches = [dict(**path[0], continuation=path[1:], value=v)
                    for path, v in zip(traces[i], values, strict=True)]
        trace = dict(mode=cfg.mode, selected=j, greedy=greedy, matched_depth=len(layers[i]),
                     changed=(j!=greedy),fallback=(j==0 and max(values)>values[0]), branches=branches)
        result.append(dict(**roots[i][j], trace=trace))
    return result
