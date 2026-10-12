"""Write a local inference config without changing the historical experiment."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DAILY = ROOT / 'AAAI_daily_pmm192_20261010'

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-root', required=True, type=Path, help='Directory containing official model folders')
    p.add_argument('--persuadee', required=True, type=Path, help='Merged shared Persuadee checkpoint')
    p.add_argument('--pmm', choices=['pmm', 'pmm_epoch3_zero', 'pmm_epoch3_128'], default='pmm_epoch3_zero')
    p.add_argument('--output', type=Path, default=DAILY / 'experiment.local.json')
    a = p.parse_args()
    config = json.loads((DAILY / 'experiment.json').read_text())
    config.update(root=str(DAILY), data=str(DAILY / 'data'), output=str(DAILY / 'results' / ('local-'+a.pmm)),
                  python='python3', warm_start_adapter=str(ROOT / 'weights/daily_warm_start'),
                  base_world_model=str(a.model_root.resolve() / 'Qwen2.5-7B-Instruct'),
                  persuadee=str(a.persuadee.resolve()), judge=str(a.model_root.resolve() / 'Qwen3-14B'))
    config['actors'] = {key:str(a.model_root.resolve() / Path(value).name) for key,value in config['actors'].items()}
    config['world_models'] = {key:str(DAILY / 'models' / (a.pmm if key=='pmm' else key)) for key in config['world_models']}
    config['source_revision'] = config['revision']
    config['revision'] += '_local_'+a.pmm
    config['reproduction_note'] = 'PMM checkpoint changed to '+a.pmm+'; historical scores in results are not scores of this new checkpoint.'
    a.output.write_text(json.dumps(config, indent=2)+'\n')
    print(a.output)

if __name__ == '__main__':
    main()
