"""Import only paper2's ordinary Qwen LoRA adapter; keep its custom ECLP heads out."""
import argparse
import json
from pathlib import Path
from utils.artifacts import write_json,sha256_file

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args()
    c=json.loads(Path(a.config).read_text());adapter=Path(c['warm_start_adapter'])
    from merge_adapter import merge_adapter_model
    spec=json.loads((adapter/'adapter_config.json').read_text())
    if Path(spec['base_model_name_or_path']).resolve()!=Path(c['base_world_model']).resolve():raise ValueError('Backbone mismatch')
    checkpoint=json.loads((adapter.parent/'checkpoint.json').read_text())
    train_ids=set(checkpoint['provenance']['scenario_ids'])
    manifest=json.loads((Path(c['data'])/'manifest.json').read_text())
    if train_ids & set(manifest['selected_scenario_ids']['rl']):raise ValueError('Warm-start RL contamination')
    tests=[json.loads(l) for l in (Path(c['data'])/'evaluation_points_from_start192.jsonl').open()]
    if train_ids & {t['scenario_id'] for t in tests}:raise ValueError('Warm-start test contamination')
    output=Path(c['root'])/'models/warm_start'
    merge_adapter_model(c['base_world_model'],str(adapter),str(output),precision='bf16',add_strategy_tokens=False)
    write_json(output/'training_contract.json',{'task':'paper2_qwen_sft_warm_start','base_model':c['base_world_model'],
        'adapter':str(adapter),'adapter_sha256':sha256_file(adapter/'adapter_model.safetensors'),
        'scenario_count':len(train_ids),'purpose':'warm start; subsequent Daily action-conditioned reply SFT required',
        'heads_imported':False,'original_sft_task':'ECLP public utterance supervision, not a ready-made reply world model',
        'precision':'bf16','rl_and_test_overlap':0})

if __name__=='__main__':main()
