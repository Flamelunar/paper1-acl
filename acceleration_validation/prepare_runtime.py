"""Restore validated kernel packages to local storage from the durable wheel bundle."""
import hashlib,json,os,zipfile
from pathlib import Path
base=Path(__file__).resolve().parent
local=Path('/tmp/aaai_acceleration_20261007');packages=local/'packages'
files=['flash_linear_attention-0.3.2-py3-none-any.whl','fla_core-0.3.2-py3-none-any.whl','einops-0.8.1-py3-none-any.whl','causal_conv1d-1.5.2-cp311-cp311-linux_x86_64.whl']
manifest=base/'runtime_bundle_manifest.json'
hashes={name:hashlib.sha256((base/name).read_bytes()).hexdigest() for name in files}
if manifest.exists():
 assert json.loads(manifest.read_text())['sha256']==hashes,'Kernel wheel bundle changed'
else:manifest.write_text(json.dumps({'sha256':hashes,'cuda_arch':'SM80','torch':'2.6.0+cu118','precision':'bf16'},indent=2)+'\n')
if not (packages/'causal_conv1d/__init__.py').exists():
 packages.mkdir(parents=True,exist_ok=True)
 for name in files:
  with zipfile.ZipFile(base/name) as z:z.extractall(packages)
for name in ['cache','tmp']:(local/name).mkdir(exist_ok=True)
print('Validated kernel package bundle ready:',packages)
