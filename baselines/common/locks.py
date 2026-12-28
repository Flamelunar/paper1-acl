"""Single-GPU workers. All writers of a given result directory must serialize."""
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
from pathlib import Path

LOCK_DIR = Path(__file__).resolve().parent


def device_uuid():
    import torch
    return str(torch.cuda.get_device_properties(0).uuid)


@contextmanager
def gpu_lock(output=None):
    # Old jobs with no output key retain exclusive use of the shared gate.
    with ExitStack() as stack:
        def take(name, mode):
            handle = stack.enter_context((LOCK_DIR / name).open("a"))
            fcntl.flock(handle, mode)

        take(".ctom.lock", fcntl.LOCK_EX if output is None else fcntl.LOCK_SH)
        if output is not None:
            key = hashlib.sha256(str(Path(output).resolve()).encode()).hexdigest()
            take(f".task-{key}.lock", fcntl.LOCK_EX)
            uuid = device_uuid()
            take(f".gpu-{uuid}.lock", fcntl.LOCK_EX)
            print("locked GPU", uuid, "output", output, flush=True)
        yield
