"""External scheduling wrapper: estimate loaded BF16 bytes from tensor shapes."""
import argparse
import functools
import json
import math
from pathlib import Path
import struct
import sys

PROJECT = Path('/app/hzj/liujianjian/ljj-1-paper/AAAIpersuasion-codedata')
sys.path.insert(0, str(PROJECT))
import scripts.parallel_shared_supervisor as supervisor

FLOAT_DTYPES = {'F64', 'F32', 'F16', 'BF16'}
INTEGER_BYTES = {'I64': 8, 'U64': 8, 'I32': 4, 'U32': 4, 'I16': 2, 'U16': 2,
                 'I8': 1, 'U8': 1, 'BOOL': 1}
ORIGINAL_FLOAT_BYTES = {'F64': 8, 'F32': 4, 'F16': 2, 'BF16': 2}

@functools.lru_cache(maxsize=None)
def estimate(path):
    root = Path(path)
    if not root.is_absolute():
        root = PROJECT / root
    index = root / 'model.safetensors.index.json'
    if index.exists():
        manifest = json.loads(index.read_text())
        files = sorted(set(manifest['weight_map'].values()))
    else:
        files = sorted(p.name for p in root.glob('*.safetensors'))
    if not files:
        raise ValueError(f'No safetensors weights to estimate: {root}')
    disk_bytes = loaded_bytes = tensor_count = 0
    dtypes = {}
    for name in files:
        with (root / name).open('rb') as handle:
            raw_length = handle.read(8)
            if len(raw_length) != 8:
                raise ValueError(f'Invalid safetensors header: {root / name}')
            length = struct.unpack('<Q', raw_length)[0]
            if length > 64 * 1024 * 1024:
                raise ValueError('Unexpected safetensors header size')
            header = json.loads(handle.read(length))
        for key, tensor in header.items():
            if key == '__metadata__':
                continue
            count = math.prod(tensor['shape'])
            dtype = tensor['dtype']
            if dtype in FLOAT_DTYPES:
                disk_bytes += count * ORIGINAL_FLOAT_BYTES[dtype]
                loaded_bytes += count * 2
            elif dtype in INTEGER_BYTES:
                disk_bytes += count * INTEGER_BYTES[dtype]
                loaded_bytes += count * INTEGER_BYTES[dtype]
            else:
                raise ValueError(f'Unsupported/quantized tensor dtype: {dtype}')
            tensor_count += 1
            dtypes[dtype] = dtypes.get(dtype, 0) + count
    return {'path': str(root), 'on_disk_tensor_bytes': disk_bytes,
            'loaded_bf16_tensor_bytes': loaded_bytes, 'tensor_count': tensor_count,
            'source_dtype_parameter_counts': dtypes, 'runtime_reserve_mib': 8192,
            'original_estimate_mib': int(disk_bytes / 1024**2) + 8192,
            'bf16_estimate_mib': int(loaded_bytes / 1024**2) + 8192}

def bf16_memory_mib(path):
    return estimate(str(path))['bf16_estimate_mib']

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--poll-seconds', type=int, default=10)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    assert cfg['inference']['precision'] == 'bf16'
    if args.check_only:
        rows = [estimate(path) for path in cfg['backbones'].values()]
        target = Path(cfg['outputs_root']) / 'supervisor/bf16_memory_estimates.json'
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({'precision': 'bf16', 'weights_modified': False, 'models': rows}, indent=2) + '\n')
        print(json.dumps(rows, indent=2))
        return
    supervisor.weight_memory_mib = bf16_memory_mib
    sys.argv = [sys.argv[0], '--config', str(args.config), '--poll-seconds', str(args.poll_seconds)]
    supervisor.main()

if __name__ == '__main__':
    main()
