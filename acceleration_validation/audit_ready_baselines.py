"""Check ready SFT/MA2P contracts without loading models or running inference."""
import hashlib
import json
import os
from pathlib import Path
import sys

BASE = Path('/app/hzj/liujianjian/ljj-1-paper')
PROJECT = BASE / 'AAAIpersuasion-codedata'
sys.path.insert(0, str(PROJECT))
os.chdir(PROJECT)
from evaluation.revision_config import RevisionConfig, build_runners
from evaluation.ma2p import choose_meta_strategy, render

cfg = json.loads((PROJECT / 'configs/main_experiment_remaining_baselines_v12_20261007_eval169.json').read_text())
cases = []
for backbone, base in cfg['backbones'].items():
    for method in ('sft', 'ma2p'):
        runtime = RevisionConfig.from_experiment(cfg)
        runtime.method, runtime.backbone, runtime.wm_analysis_budget = method, backbone, 512
        runtime.world_model = base if method == 'ma2p' else str(PROJECT / cfg['runs_root'] / backbone / 'structured_strategy_merged')
        runtime.validate()
        runners = build_runners(runtime)
        assert not runners['world_model']._loaded
        assert runtime.precision == 'bf16'
        assert runtime.parse_retry_limit == runtime.retry_limit == runtime.factual_retry_limit == 0
        cases.append({'backbone': backbone, 'method': method, 'checkpoint': runtime.world_model,
                      'contract_valid': True, 'model_loaded': False})
root, kb = Path(cfg['baselines']['ma2p_root']), Path(cfg['baselines']['ma2p_kb'])
meta = choose_meta_strategy({}, kb)
assert meta['outcome_statistics_used'] is False
assert meta['available_meta_strategies']
render(root, 'perception_preventive_generative_inference.txt', 'background', 'goal', '(empty)')
render(root, 'world_model_first_round_strategy.txt', 'background', 'goal')
render(root, 'world_model_refine_high_level_strategy.txt', 'history', 'background', 'goal',
       {'content': 'c', 'belief': 'b', 'desire': 'd'}, {'content': 'c', 'belief': 'b', 'desire': 'd'},
       meta['available_meta_strategies'][0])
report = {'passed': True, 'cases': cases, 'ma2p_knowledge_base_sha256': hashlib.sha256(kb.read_bytes()).hexdigest(),
          'ma2p_catalog_only': True, 'ma2p_outcome_statistics_used': False,
          'ma2p_templates_rendered': True, 'gpu_inference_performed': False}
target = BASE / 'AAAI_remaining_baselines_v12_20261007_eval169/continuation/ready_baseline_audit.json'
target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
print(json.dumps(report, ensure_ascii=False, indent=2))
