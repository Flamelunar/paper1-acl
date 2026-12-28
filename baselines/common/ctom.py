"""CToMPersu generation and post-hoc evaluation for additional baselines."""
import argparse
import fcntl
import json
from pathlib import Path
import re
import sys

import torch
from transformers import GenerationConfig

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'evaluation'))
from Baseline1_Direct import direct


@torch.inference_mode()
def generate(engine, conversations, seed, limit, temperature=0.7, top_p=0.9):
    texts = [engine.tok.apply_chat_template(c, tokenize=False, enable_thinking=False, add_generation_prompt=True)
             for c in conversations]
    inputs = engine.tok(texts, padding=True, return_tensors='pt', add_special_tokens=False,
                        return_token_type_ids=False).to('cuda')
    torch.manual_seed(seed)
    sampling = dict(temperature=temperature, top_p=top_p, top_k=0) if temperature else {}
    config = GenerationConfig(do_sample=bool(temperature), max_new_tokens=limit,
                              pad_token_id=engine.tok.pad_token_id,
                              eos_token_id=engine.model.generation_config.eos_token_id, **sampling)
    out = engine.model.generate(**inputs, generation_config=config)
    return engine.tok.batch_decode(out[:, inputs.input_ids.size(1):], skip_special_tokens=True)


def generate_dialogues(method, run, data, seed):
    cache = run / 'batches'
    cache.mkdir(exist_ok=True)
    rows = [dict(id=f'ctom-{i:04}', scenario=s, seed=seed, dialogue=[], raw=[], trace=[])
            for i, s in enumerate(data, 1)]
    output = run / 'full_dialogues.json'
    if hasattr(method, 'prepare'):
        method.prepare(run, rows, seed)
        torch.cuda.empty_cache()
    engine = direct.Engine()
    size = direct.CFG['batch_size']
    for turn in range(1, 5):
        for role in ('persuader', 'persuadee'):
            for i in range(0, len(rows), size):
                batch = rows[i:i+size]
                ids = [row['id'] for row in batch]
                path = cache / f'r{turn}_{role}_{i:04}.json'
                rng = seed * 1000000 + turn * 10000 + (5000 if role == 'persuadee' else 0) + i
                if path.exists():
                    saved = json.loads(path.read_text())
                    if saved['ids'] != ids or saved['rng'] != rng:
                        raise ValueError(path)
                    replies = saved['outputs']
                else:
                    engine.load(method.model)
                    engine.load(direct.CFG['persuadee'])
                    if role == 'persuader':
                        engine.load(method.model)
                        replies = method.reply(engine, batch, turn, rng)
                    else:
                        prompts = [direct.prompt(row, role, turn) for row in batch]
                        replies = engine.speak(prompts, role, rng)
                    direct.write(path, dict(ids=ids, rng=rng, outputs=replies))
                    direct.log(turn, role, i+len(batch), '/', len(rows))
                for row, item in zip(batch, replies, strict=True):
                    text = item['utterance']
                    if not text.startswith(role+': ') or not text.split(':',1)[1].strip():
                        raise ValueError(path)
                    row['dialogue'].append(text)
                    row['raw'].append(item['raw'])
                    if role == 'persuader':
                        row['trace'].append(item['trace'])
        direct.write(run / f'round_{turn}.json', rows)
    direct.write(output, rows)
    direct.write(run / 'generation_complete.json', dict(records=len(rows), rounds=4,
                 sha256=direct.digest(output), utterances=8*len(rows)))


def evaluate_run(method, run, data, smoke):
    import evaluate
    file = run / 'full_dialogues.json'
    rows = json.loads(file.read_text())
    marker = json.loads((run/'generation_complete.json').read_text())
    if marker['sha256'] != direct.digest(file) or len(rows) != len(data):
        raise ValueError('Incomplete generation')
    for i, row in enumerate(rows):
        if (row['id'] != f'ctom-{i+1:04}' or row['scenario'] != data[i]
                or len(row['dialogue']) != 8):
            raise ValueError(row['id'])
        row['checks'] = []
    spec = dict(model=evaluate.SPEC['model'], prompt=evaluate.SPEC['success'],
                dialogue=marker['sha256'], precision='BF16', batch_size=12)
    freeze(run/'evaluation_manifest.json', spec)
    engine = direct.Engine()
    for t in range(1,5):
        active = [r for r in rows if not r['checks'] or not r['checks'][-1]['success']]
        if not active:
            break
        path = run / f'success_round_{t}.json'
        ids = [a['id'] for a in active]
        if path.exists():
            saved = json.loads(path.read_text())
            if saved['ids'] != ids:
                raise ValueError(path)
            checks = saved['checks']
        else:
            engine.load(spec['model'])
            checks = []
            for i in range(0,len(active),12):
                batch = [dict(scenario=r['scenario'],dialogue=r['dialogue'][:2*t])
                         for r in active[i:i+12]]
                checks.extend(evaluate.judge(engine, 'success', batch))
            direct.write(path, dict(ids=ids, checks=checks))
        for row, check in zip(active, checks, strict=True):
            row['checks'].append(check)
        direct.log('judged',t,len(active))
    scores = [dict(id=r['id'], checks=r['checks'], success=r['checks'][-1]['success'],
                   turns=len(r['checks'])) for r in rows]
    if any(not s['success'] and s['turns'] != 4 for s in scores):
        raise ValueError('Unfinished evaluation')
    success = 100*sum(s['success'] for s in scores)/len(rows)
    turns = sum(s['turns'] for s in scores)/len(rows)
    direct.write(run/'evaluations.json', scores)
    direct.write(run/'summary.json', dict(success=success, avg_turn=turns))
    if not smoke:
        table = ROOT/'RESULTS.md'
        label = method.name
        line = f'| {label} | {success:.2f} | {turns:.2f} |'
        updated, count = re.subn(r'^\| '+re.escape(label)+r' \|.*$', line,
                                 table.read_text(), flags=re.M)
        if count != 1:
            raise ValueError(table)
        direct.write(table, updated.rstrip())
    direct.log('DONE',method.name,run)


def freeze(path, content):
    if path.exists() and json.loads(path.read_text()) != content:
        raise ValueError(f'Protocol changed: {path}')
    direct.write(path, content)
