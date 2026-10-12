"""Record the actual Gemma variant without substituting checkpoints."""
import hashlib
import json
from pathlib import Path

BASE = Path('/app/hzj/liujianjian/ljj-1-paper')
MODEL = Path('/app/hzj/models/gemma-2-9b')
PROJECT = BASE / 'AAAIpersuasion-codedata'
tokenizer = json.loads((MODEL / 'tokenizer_config.json').read_text())
generation = json.loads((MODEL / 'generation_config.json').read_text())
card = (MODEL / 'README.md').read_text()
parent = json.loads((PROJECT / 'runs/main_v1/gemma2/structured_merged/training_contract.json').read_text())
assert 'returnModelRepoId=google/gemma-2-9b)' in card
assert not tokenizer.get('chat_template')
assert generation['eos_token_id'] == 1
assert parent['base_model'] == str(MODEL)
report = {
    'backbone': 'gemma2', 'model_path': str(MODEL),
    'upstream_id_from_model_card': 'google/gemma-2-9b',
    'variant': 'pretrained_base', 'instruction_tuned': False,
    'consistent_with_preserved_pmm_base': True,
    'inference_precision': 'bf16 (explicit runtime override)',
    'reporting_note': 'Gemma uses the pretrained base variant. It must not be described as Gemma-2-9B-IT or an untouched instruction-tuned checkpoint.',
    'evidence_sha256': {name: hashlib.sha256((MODEL / name).read_bytes()).hexdigest()
                        for name in ['README.md', 'config.json', 'tokenizer_config.json', 'generation_config.json']},
    'preserved_pmm_sft_contract_sha256': hashlib.sha256((PROJECT / 'runs/main_v1/gemma2/structured_merged/training_contract.json').read_bytes()).hexdigest(),
}
target = BASE / 'AAAI_all18_progress_20261007/gemma_backbone_identity.json'
target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
print(json.dumps(report, ensure_ascii=False, indent=2))
