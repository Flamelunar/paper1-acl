#!/usr/bin/env python3
"""Read-only environment/model/data audit. No model weight loading or API calls."""
from __future__ import annotations
import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.prepare_revision_data import prepare
from utils.artifacts import sha256_file, write_json
from utils.evaluation_io import read_json_or_jsonl
from evaluation.modern_pipeline import normalize_item


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('artifacts/preflight.json'))
    a=p.parse_args(); cfg=json.loads(a.config.read_text(encoding='utf-8'))
    report={'status':'pending','python':sys.version,'checks':{},'model_metadata':{},'no_model_loading':True,'no_api_calls':True}
    errors=[]
    if sys.version_info < (3,10): errors.append('Python >=3.10 required')
    for package, minimum in [('transformers',(5,12)),('torch',(2,4)),('peft',(0,19)),('trl',(1,5))]:
        try:
            version=importlib.metadata.version(package)
            major_minor=tuple(int(p) for p in version.split('+')[0].split('.')[:2])
            report['checks'][package]=version
            if major_minor < minimum: errors.append(f'{package} needs >= {minimum}')
        except importlib.metadata.PackageNotFoundError: errors.append(f'Missing dependency: {package}')
    try:
        from utils.trl_compat import load_grpo_components
        load_grpo_components()
        report['checks']['grpo_trainer_import']='passed (unused bitsandbytes backend excluded)'
    except Exception as e:
        errors.append(f'GRPOTrainer import: {type(e).__name__}: {e}')
    paths={k:v['path'] for k,v in cfg['roles'].items() if 'path' in v}
    paths.update(cfg['backbones'])
    for role,path in paths.items():
        root=Path(path)
        try:
            meta=json.loads((root/'config.json').read_text(encoding='utf-8'))
            tok=json.loads((root/'tokenizer_config.json').read_text(encoding='utf-8'))
            report['model_metadata'][role]={'path':path,'model_type':meta.get('model_type'),'architectures':meta.get('architectures'),
                'chat_template_present':bool(tok.get('chat_template') or (root/'chat_template.jinja').exists()),
                'config_sha256':sha256_file(root/'config.json'), 'weights_hash_status':'not computed in read-only preflight'}
            shards=[p for p in root.iterdir() if p.suffix in {'.safetensors','.bin'} and p.is_file()]
            if not shards: errors.append(f'Missing weights: {role}')
        except Exception as e: errors.append(f'{role}: {type(e).__name__}: {e}')
    try:
        eval_rows=read_json_or_jsonl(cfg['data']['eval'])
        if len(eval_rows)!=cfg['data']['expected_eval_items']: errors.append('Evaluation item count mismatch')
        from collections import Counter
        counts=Counter(normalize_item(r,i)[0]['domain'] for i,r in enumerate(eval_rows))
        report['checks']['eval_domains']=dict(counts)
        if len(counts)!=5 or max(counts.values())-min(counts.values())>1: errors.append('Expected five balanced primary domains (counts differ by at most one)')
        audit=prepare(Path(cfg['data']['raw_source']),Path(cfg['data']['processed_dir']),Path(cfg['data'].get('training_exclusion_eval',cfg['data']['eval'])),Path(cfg['data']['revision_dir']),write=False)
        report['checks']['split_audit']=audit['splits']
    except Exception as e: errors.append(f'Data: {type(e).__name__}: {e}')
    report['errors']=errors;report['status']='passed' if not errors else 'failed'
    api_spec=cfg.get('judges',{}).get('gpt6_luna',cfg.get('deferred_judges',{}).get('gpt6_luna',{}))
    report['api_endpoint_configured']=bool(api_spec.get('base_url'))
    report['ma2p_kb_provenance']='Released aggregate KB; source IDs unavailable in the imported release. Fixed and not updated on test.'
    write_json(a.output,report); print(json.dumps(report,ensure_ascii=False,indent=2))
    if errors: raise SystemExit(1)


if __name__=='__main__':main()
