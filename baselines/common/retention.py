"""Two completed seed-101 experiments per baseline; never prune partial runs."""
import json
import shutil
import re
from pathlib import Path
from hashlib import sha256


def verify(folder):
    def read(name):
        return json.loads((folder / name).read_text())
    data = (folder / 'full_dialogues.json').read_bytes()
    marker = read('generation_complete.json')
    actual = sha256(data).hexdigest()
    spec = read('evaluation_manifest.json')
    if actual != marker['sha256'] or actual != spec.get('dialogue', spec.get('dialogue_sha256')):
        raise ValueError('Stale dialogue checksum')
    dialogues, scores = json.loads(data), read('evaluations.json')
    if len(dialogues) != 525 or len(scores) != 525:
        raise ValueError('Incomplete evaluation')
    for i, (r, v) in enumerate(zip(dialogues, scores, strict=True), 1):
        flags = [x['success'] for x in v['checks']]
        if (r['id'] != f'ctom-{i:04}' or v['id'] != r['id'] or len(r['dialogue']) != 8
                or not 1 <= len(flags) <= 4 or any(flags[:-1])
                or any(type(f) is not bool for f in flags)
                or flags[-1] != v['success'] or len(flags) != v['turns']
                or (not flags[-1] and len(flags) != 4)):
            raise ValueError(f'Bad record {i}')
    summary = read('summary.json')
    for key, expected in [('success', 100 * sum(s['success'] for s in scores) / 525),
                          ('avg_turn', sum(s['turns'] for s in scores) / 525)]:
        if abs(summary[key] - expected) > 1e-8:
            raise ValueError('Summary mismatch')


def snapshot(folder, files, root):
    """Store source and prompt versions beside the results. No models or datasets."""
    for src in files:
        src = Path(src).resolve()
        if not src.is_relative_to(root):
            continue
        dst = folder / 'source' / src.relative_to(root)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and dst.read_bytes() != src.read_bytes():
            raise ValueError(f'Changed source: {src}')
        if not dst.exists():
            shutil.copy2(src, dst)


def finish(folder):
    verify(folder)
    marker = folder / '.complete'
    if not marker.exists():
        marker.touch()
    root = folder.parent
    candidates = []
    for p in root.iterdir():
        if p.is_symlink() or not p.is_dir():
            continue
        if not (re.fullmatch(r'run_[0-9a-f]{12}', p.name)
                or p.name in ('ctom_int8_v1', 'prompt_batch12')):
            continue
        flag = p / '.complete'
        if flag.is_file() and (p / 'source').is_dir():
            candidates.append(p)
    candidates.sort(key=lambda p: (p.joinpath('.complete').stat().st_mtime_ns, p.name))
    for p in candidates:
        legacy = {'ctom_int8_v1': '101', 'prompt_batch12': 'eval/101'}
        verify(p / legacy.get(p.name, ''))
    for p in candidates[:-2]:
        if p != folder:
            shutil.rmtree(p)
