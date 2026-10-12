"""Collect final adapters as independently verifiable GitHub release assets."""
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT.parent / 'paper1-www-assets'
SSH = ['ssh', '-p', '3389', 'hzj@10.107.18.20']
BASE = '/app/hzj/liujianjian/'
PAPER = BASE + 'ljj-1-paper/'
REMOTE = '''
import json
from pathlib import Path
base=Path('/app/hzj/liujianjian')
paper=base/'ljj-1-paper'
items=[]
def add(name,source,target,category):
    p=Path(source)
    if not (p/'adapter_model.safetensors').is_file():
        raise RuntimeError('Missing final adapter: '+str(p))
    files=[x for x in p.iterdir() if x.is_file() and x.name!='training_args.bin' and not x.name.startswith('.')]
    items.append(dict(name=name,source=str(p),target=target,category=category,
        original_base=json.loads((p/'adapter_config.json').read_text())['base_model_name_or_path'],
        files=[dict(name=x.name,size=x.stat().st_size,mtime_ns=x.stat().st_mtime_ns) for x in sorted(files)]))
daily=paper/'AAAI_daily_pmm192_20261010'
for mode in ['sft','grpo_only','sft_grpo','pmm','pmm_epoch3_zero','pmm_epoch3_128']:
    add('daily-'+mode,daily/'training'/mode,'AAAI_daily_pmm192_20261010/training/'+mode,'latest_daily')
add('daily-warm-start',base/'ljj-2-paper/eclp_runs_gpu4/sft_full/checkpoint-007484/adapter','weights/daily_warm_start','dependency')
for backbone in ['qwen25','llama31','gemma2']:
    for mode in ['strategy','transition','structured','compact','grpo_only','sft_grpo']:
        target='AAAIpersuasion-codedata/runs/main_v1/'+backbone+'/'+mode+'_adapter'
        add('ctompersu-'+backbone+'-'+mode,paper/target,target,'ctompersu')
    adapter='structured_strategy_adapter_gpu4_retry2' if backbone=='gemma2' else 'structured_strategy_adapter'
    target='AAAIpersuasion-codedata/runs/main_strategy_baselines_v4_20261007/'+backbone+'/'+adapter
    add('strategy-v4-'+backbone,paper/target,target,'latest_strategy_baseline')
add('shared-persuadee',base/'Qwen3.5-9B-persuadee/adapter','weights/shared_persuadee','shared')
for mode in ['sft','rl']:
    add('latentratt-qwen25-'+mode,base/('qwen2.5-7b-latentRATT-all-59868/'+mode+'/adapter'),'weights/latentratt/qwen25/'+mode+'/adapter','baseline')
for backbone in ['meta_llama31','deepseek_r1_qwen14b']:
    for mode in ['baseline2_dialogue_sft','baseline3_isr_sft','baseline3_simdpo']:
        add(backbone+'-'+mode,base/('persuader_atapter_save/'+backbone+'/'+mode),'weights/persuader_baselines/'+backbone+'/'+mode,'baseline')
for mode,sub in [('sft','sft/adapter'),('rl','rl_fp32_accum16_lr1e7_20261008/adapter')]:
    add('latentratt-llama31-'+mode,base/('persuader_atapter_save/meta_llama31/baseline5_latentratt/'+sub),'weights/latentratt/llama31/'+mode+'/adapter','baseline')
print(json.dumps(items))
'''

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    ASSETS.mkdir(exist_ok=True)
    items = json.loads(subprocess.check_output(SSH + ['python3', '-'], input=REMOTE.encode()))
    manifest = {'snapshot': '2026-10-12', 'release': 'weights-20261012', 'adapters': items,
                'incomplete_excluded': ['DeepSeek LatentRATT: only intermediate SFT checkpoints, no final RL adapter']}
    (ROOT / 'metadata/weights.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    for item in items:
        asset = ASSETS / (item['name'] + '.tar.gz')
        if not asset.exists():
            # Remote paths are fixed inventory paths with no shell metacharacters.
            args = SSH + ['tar', '-czf', '-', '-C', item['source']] + [f['name'] for f in item['files']]
            temp = asset.with_suffix('.partial')
            with temp.open('wb') as out:
                subprocess.run(args, stdout=out, check=True)
            temp.replace(asset)
        with tarfile.open(asset) as archive:
            members = {m.name: m for m in archive.getmembers()}
            for f in item['files']:
                m = members[f['name']]
                if m.size != f['size']:
                    raise RuntimeError('Archive size mismatch: '+item['name'])
                h = hashlib.sha256()
                with archive.extractfile(m) as stream:
                    for chunk in iter(lambda: stream.read(8*1024*1024), b''):
                        h.update(chunk)
                f['sha256'] = h.hexdigest()
                if f['name'] != 'adapter_model.safetensors':
                    target = ROOT / item['target'] / f['name']
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.extractfile(m).read())
        item['asset'] = asset.name
        item['asset_size'] = asset.stat().st_size
        item['asset_sha256'] = digest(asset)
        (ROOT / 'metadata/weights.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
        print(item['name'], item['asset_size'], flush=True)

if __name__ == '__main__':
    main()
