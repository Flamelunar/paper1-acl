"""Batch-first, four-round CToMPersu protocol for the five frozen-model baselines."""
import argparse
import hashlib
import re
import tempfile
from contextlib import nullcontext
import fcntl
import json
from pathlib import Path

from common import ctom, retention
from common.ctom import direct

BASE = Path(__file__).resolve().parent
CFG = direct.CFG


class Direct:
    name = 'Direct (Zero-shot)'
    model = CFG['persuader']

    def reply(self, engine, batch, turn, seed):
        return engine.speak([direct.prompt(r,'persuader',turn) for r in batch], 'persuader', seed)


def load_method(name):
    if name == 'direct':
        return Direct(), direct.BASE, []
    if name == 'cot':
        from Baseline2_CoT import prompt_v2 as impl
        method = impl.CoT()
    elif name == 'tomap':
        from Baseline3_ToMAP import prompt_v2 as impl
        method = impl.ToMAPPrompt()
    elif name == 'strategic':
        from Baseline4_Strategic import prompt_v2 as impl
        method = impl.Strategic()
    else:
        impl = None
    if impl:
        path = Path(impl.__file__)
        files = [path]
        if name == 'tomap':
            files.append(path.with_name('run_prompt.py'))
        return method, path.parent, files
    if name == 'ma2p':
        from Baseline5_MA2P import run
        return run.MA2P(), run.BASE, [Path(run.__file__), run.KB, *sorted(run.METHOD.glob('*.txt'))]
    raise ValueError(name)


def generate(method, folder, data, seed):
    engine = direct.Engine()
    batches = folder/'batches'
    batches.mkdir(exist_ok=True)
    complete = []
    for start in range(0, len(data), 12):
        batch = [dict(id=f'ctom-{i+1:04}',scenario=data[i],seed=seed,dialogue=[],raw=[],trace=[])
                 for i in range(start,min(start+12,len(data)))]
        ids = [r['id'] for r in batch]
        for turn in range(1,5):
            for role in ('persuader','persuadee'):
                path = batches/f'{start:04}_r{turn}_{role}.json'
                rng = seed*1000000 + turn*10000 + start + (5000 if role=='persuadee' else 0)
                if path.exists():
                    saved = json.loads(path.read_text())
                    if saved['ids'] != ids or saved['rng'] != rng:
                        raise ValueError(path)
                    outputs = saved['outputs']
                else:
                    engine.load(method.model)
                    engine.load(CFG['persuadee'])
                    if role=='persuader':
                        engine.load(method.model)
                        outputs = method.reply(engine,batch,turn,rng)
                    else:
                        tasks = [direct.prompt(r,role,turn) for r in batch]
                        outputs = engine.speak(tasks,role,rng)
                for row,item in zip(batch,outputs,strict=True):
                    msg = item['utterance']
                    if not msg.startswith(role+': ') or not msg.split(':',1)[1].strip():
                        raise ValueError(path)
                    row['dialogue'].append(msg)
                    row['raw'].append(item['raw'])
                    if role=='persuader':
                        row['trace'].append(item.get('trace',{}))
                if not path.exists():
                    direct.write(path,dict(ids=ids,rng=rng,outputs=outputs))
                direct.log(method.name,'batch',start//12+1,'turn',turn,role)
        direct.write(batches/f'{start:04}_complete.json',batch)
        complete.extend(batch)
        direct.log('Completed dialogues',len(complete),'/',len(data))
    if hasattr(method, 'save_review'):
        method.save_review(folder, complete)
    file = folder/'full_dialogues.json'
    direct.write(file,complete)
    direct.write(folder/'generation_complete.json',dict(records=len(data),rounds=4,
                 sha256=direct.digest(file),utterances=8*len(data)))
