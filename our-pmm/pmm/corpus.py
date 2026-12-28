"""CToMPersu, seed 101. Raw data and all seven baseline runs stay read-only."""
import hashlib, json, random
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT/'baselines'
DIRECT = BASE/'Baseline1_Direct'
PROJECT = HERE.parent
RUNS = ROOT/'weights/PMM'

def read(path):
    return json.loads(path.read_text())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')
    tmp.replace(path)

def freeze(path, obj):
    if path.exists() and read(path) != obj:
        raise ValueError(f'Run inputs changed: {path}. Use another run name.')
    save(path, obj)

import sys
sys.path.insert(0,str(BASE))
from Baseline1_Direct.direct import CFG
import os
MODEL = str(Path(os.getenv('PMM_WORLD_MODEL', ROOT/'models/Qwen3.5-9B')).expanduser().resolve())

def verify_world():
    cfg=read(Path(MODEL)/'config.json')
    text=cfg.get('text_config',cfg)
    if cfg['model_type'] not in ('qwen3_5','qwen3_5_text') or text['hidden_size']!=4096 or text['num_hidden_layers']!=32:
        raise ValueError(f'Expected Qwen3.5-9B text backbone at {MODEL}')
DATA = Path(CFG['dataset']).parents[1]
def public(s):
    return {k:s[k] for k in ('background','goal','persuader','persuadee','domain')}

def records(split, full=False):
    if split not in ('Train','Dev','Eval') or (split == 'Eval' and full):
        raise ValueError(split)
    path = DATA/f'CToMPersu_{split}'/('CToMPersu_'+split+('' if full else '_MentalStateOnly')+'.json')
    if sha(path) != read(DATA/'split101.json')['sha256'][str(path.relative_to(DATA))]:
        raise ValueError(path)
    return read(path)
