"""Build a single-host torchrun command without relying on hostname routing."""
from __future__ import annotations

import socket


def single_host_ddp_command(python: str, worker_argv: list[str], processes: int = 2) -> list[str]:
    if processes < 2:
        raise ValueError('DDP requires at least two local workers')
    # The host's pd182 mapping is unreachable from the host itself. Static
    # rendezvous on loopback avoids torchrun --standalone's hostname lookup.
    # An ephemeral port also avoids colliding with an unrelated training job.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
    return [python, '-m', 'torch.distributed.run', '--nnodes=1', '--node_rank=0',
            f'--nproc_per_node={processes}', '--rdzv_backend=static',
            '--master_addr=127.0.0.1', f'--master_port={port}', *worker_argv]
