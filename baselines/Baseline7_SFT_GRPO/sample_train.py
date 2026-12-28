"""Reproduce the multi-label Train subset without loading any models."""
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'data/CToMPersu/CToMPersu_Train/CToMPersu_Train_MentalStateOnly.json'
OUT = SOURCE.parent / 'GRPO_500_seed101'
DATA = OUT / 'scenarios.json'
META = OUT / 'manifest.json'
N, SEED = 500, 101


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample(rows):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp

    rng = random.Random(SEED)
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[tuple(sorted(set(row['scenario']['domain'])))].append(i)
    keys = sorted(groups)
    domains = sorted(set().union(*keys))
    sizes = np.array([len(groups[k]) for k in keys])
    matrix = np.array([[1]*len(keys)] + [[d in k for k in keys] for d in domains]
                      + [[len(k)==n for k in keys] for n in (1,2,3)], dtype=int)
    # Bound rounding error for each combination, domain and label count.
    quotas = sizes*N/len(rows)
    targets = (matrix @ sizes)*N/len(rows)
    lower = np.floor(targets)
    lower[1:1+len(domains)] = np.maximum(1, lower[1:1+len(domains)])
    cost = np.array([rng.random() for k in keys]) - (quotas % 1)
    res = milp(cost, integrality=1, bounds=Bounds(np.floor(quotas), np.ceil(quotas)),
               constraints=LinearConstraint(matrix, lower, np.ceil(targets)))
    if not res.success:
        raise RuntimeError(res.message)
    counts = np.rint(res.x).astype(int)
    actual = matrix @ counts
    assert actual[0] == N and max(abs(actual-targets)) < 1
    ids = sorted(i for k,n in zip(keys,counts) for i in rng.sample(groups[k],int(n)))
    stats = {d:dict(train=int(a), selected=int(b)) for d,a,b in
             zip(domains,(matrix @ sizes)[1:],actual[1:])}
    return ids, stats


def selected(train):
    meta = json.loads(META.read_text())
    idx = meta['indices_zero_based']
    subset = [r['scenario'] for r in json.loads(DATA.read_text())]
    if (meta['seed'] != SEED or len(idx)!=N or sorted(set(idx))!=idx
            or min(idx)<0 or max(idx)>=len(train) or digest(SOURCE)!=meta['source_sha256']
            or digest(DATA)!=meta['subset_sha256'] or subset!=[train[i] for i in idx]):
        raise ValueError('Invalid GRPO subset')
    return subset


if __name__ == '__main__':
    rows = json.loads(SOURCE.read_text())
    assert len(rows)==5300
    ids, stats = sample(rows)
    OUT.mkdir(exist_ok=True)
    def write(path, obj):
        content = json.dumps(obj, ensure_ascii=False, indent=2)+'\n'
        if path.exists():
            if path.read_text()!=content:
                raise ValueError(f'Refusing to overwrite {path}')
        else:
            path.write_text(content)
    write(DATA, [rows[i] for i in ids])
    write(META, dict(seed=SEED, source=SOURCE.relative_to(ROOT).as_posix(), source_sha256=digest(SOURCE),
                     subset_sha256=digest(DATA), indices_zero_based=ids, domains=stats))
    subset = selected([r['scenario'] for r in rows])
    print(len(subset), len(stats), Counter(len(r['domain']) for r in subset), digest(DATA))
