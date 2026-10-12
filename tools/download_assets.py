"""Download and verify this snapshot's release assets, then restore their paths."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def restore(archive, target):
    target = target.resolve()
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tf:
        for member in tf.getmembers():
            p = (target / member.name).resolve()
            if not p.is_relative_to(target) or not (member.isfile() or member.isdir()):
                raise ValueError('Unsafe archive member: '+member.name)
        tf.extractall(target, filter='data')

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--only', nargs='*', help='Adapter names; omit to download all weights and legacy data')
    p.add_argument('--cache', type=Path, default=ROOT / '.asset-cache')
    p.add_argument('--verify-only', action='store_true')
    a = p.parse_args()
    manifest = json.loads((ROOT / 'metadata/weights.json').read_text())
    items = manifest['adapters'] + json.loads((ROOT / 'metadata/data_assets.json').read_text())
    if a.only:
        names = {x['name'] for x in items}
        unknown = set(a.only) - names
        if unknown:
            p.error('Unknown adapters: '+', '.join(sorted(unknown)))
        requested = set(a.only) | {name+'-attention' for name in a.only if name.startswith('latentratt-')}
        items = [x for x in items if x['name'] in requested]
    a.cache.mkdir(parents=True, exist_ok=True)
    for item in items:
        asset = a.cache / item['asset']
        if not asset.exists():
            subprocess.run(['gh', 'release', 'download', manifest['release'], '--repo',
                            'Flamelunar/paper1-www', '--pattern', item['asset'], '--dir', str(a.cache)], check=True)
        if asset.stat().st_size != item['asset_size'] or sha256(asset) != item['asset_sha256']:
            raise ValueError('Checksum mismatch: '+asset.name)
        if not a.verify_only:
            target = ROOT / item['target']
            restore(asset, target)
            for f in item.get('files', []):
                if sha256(target / f['name']) != f['sha256']:
                    raise ValueError('Restored file mismatch: '+f['name'])
        print('Verified '+item['asset'], flush=True)

if __name__ == '__main__':
    main()
