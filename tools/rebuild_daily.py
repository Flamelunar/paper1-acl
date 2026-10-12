"""Rebuild standalone Daily models from the complete adapter dependency chain."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DAILY = ROOT / 'AAAI_daily_pmm192_20261010'

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base-model', required=True, type=Path)
    p.add_argument('--mode', choices=['sft', 'grpo_only', 'sft_grpo', 'pmm', 'pmm_epoch3_zero', 'pmm_epoch3_128'], default='pmm_epoch3_zero')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    chain = [('warm_start', ROOT / 'weights/daily_warm_start', a.base_model.resolve()),
             ('sft', DAILY / 'training/sft', DAILY / 'models/warm_start')]
    if a.mode == 'grpo_only':
        chain = [('grpo_only', DAILY / 'training/grpo_only', a.base_model.resolve())]
    elif a.mode != 'sft':
        chain.append((a.mode, DAILY / 'training' / a.mode, DAILY / 'models/sft'))
    for name, adapter, base in chain:
        output = DAILY / 'models' / name
        print(json.dumps(dict(base=str(base), adapter=str(adapter), output=str(output))))
        if a.dry_run:
            continue
        if output.exists():
            raise FileExistsError('Output already exists; verify and move it before rebuilding: '+str(output))
        if not (adapter / 'adapter_model.safetensors').exists():
            raise FileNotFoundError('Download the adapter first: '+str(adapter))
        sys.path.insert(0, str(DAILY))
        from merge_adapter import merge_adapter_model
        output.parent.mkdir(parents=True, exist_ok=True)
        merge_adapter_model(str(base), str(adapter), str(output), precision='bf16', add_strategy_tokens=False)

if __name__ == '__main__':
    main()
