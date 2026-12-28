"""Reassemble and verify the two bundled data archives without downloading models."""
from pathlib import Path
import hashlib, io, tarfile, json, os
root = Path(__file__).resolve().parent
os.chdir(root)
for line in Path('data/SHA256SUMS').read_text().splitlines():
    digest, name = line.split()
    raw = b''.join(p.read_bytes() for p in sorted(root.glob(name+'.??')))
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError('Archive missing or damaged: '+name)
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:xz') as tar:
        for entry in tar:
            if entry.isdir():
                continue
            dest=(root/entry.name).resolve()
            if not entry.isfile() or not any(dest.is_relative_to(root/d) for d in ('CToMPersu','our-pmm/data')):
                raise ValueError(entry.name)
            content=tar.extractfile(entry).read()
            dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():
                if dest.read_bytes()!=content:
                    raise ValueError('Refusing to overwrite modified input: '+str(dest))
            else:
                dest.write_bytes(content)
    print(name,'OK')
for split,n in [('Train',5300),('Dev',566),('Eval',525)]:
    path=Path(f'CToMPersu/CToMPersu_{split}/CToMPersu_{split}_MentalStateOnly.json')
    assert len(json.loads(path.read_text()))==n
    print(split,n)
