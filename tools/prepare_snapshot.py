"""Remove superseded export files and package large legacy datasets."""
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT.parent / 'paper1-www-assets'

def main():
    removed = []
    markers = ['.before_', '.pre_', '.orig', '.bak', '.remote.patch', '.unified.patch']
    for p in sorted(ROOT.rglob('*')):
        if p.is_file() and (any(m in p.name for m in markers) or p.suffix == '.pyc' or p.name in {'.lock', '.compute_priority_lock'}):
            removed.append(str(p.relative_to(ROOT)))
            p.unlink()
    for p in sorted(ROOT.rglob('__pycache__'), reverse=True):
        shutil.rmtree(p)
    files = []
    for directory in ['AAAIpersuasion-codedata/data', 'latent_agents/data', 'persuasion_old/data', 'persuasion_old/human-reaction']:
        p = ROOT / directory
        if p.exists():
            files.append(p)
    asset = ASSETS / 'legacy-datasets.tar.gz'
    if files:
        with tarfile.open(asset, 'w:gz', compresslevel=1) as tf:
            for p in files:
                tf.add(p, arcname=str(p.relative_to(ROOT)))
        for p in files:
            # Keep a local excluded backup until release verification is complete.
            target = ROOT.parent / 'paper1-www-export-backup' / p.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), target)
    h = hashlib.sha256()
    with asset.open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    (ROOT / 'metadata/data_assets.json').write_text(json.dumps([dict(name='legacy-datasets', target='.', asset=asset.name,
        asset_size=asset.stat().st_size, asset_sha256=h.hexdigest())], indent=2)+'\n')
    (ROOT / 'metadata/cleanup.json').write_text(json.dumps(dict(removed_export_files=removed,
        excluded=['old experiment retries', 'optimizer states', 'intermediate checkpoints', 'duplicate merged models',
                  'binary build caches', 'superseded generation archives'],
        remote_originals='Untouched: active evaluation references remote paths; cleanup applies to upload snapshot.'), indent=2)+'\n')
    print('Removed export backups:', len(removed), 'Legacy data asset:', asset.stat().st_size)

if __name__ == '__main__':
    main()
