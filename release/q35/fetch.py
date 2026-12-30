"""Download and install the exact Chapter 1 release using Python 3.11+."""
import argparse
import concurrent.futures
import hashlib
import http.client
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
import time
import urllib.request

URL = "https://github.com/Flamelunar/paper1-acl/releases/download/our-pmm-qwen35-9b-v1/"
MANIFEST_SHA256 = "429b6fa6bfc422a4442a9cd04e4254a34588c9657da53e09731534511a6c3117"
HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def obtain(directory, spec, offline):
    name = spec["name"]
    if Path(name).name != name or "/" in name or "\\" in name:
        raise ValueError(name)
    path = directory / name

    def valid(p):
        return (p.is_file() and p.stat().st_size == spec.get("bytes", p.stat().st_size)
                and digest(p) == spec["sha256"])

    if valid(path):
        return path
    if offline:
        raise ValueError(f"Missing file or SHA-256 mismatch: {path}")
    for attempt in range(5):
        work = None
        try:
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
                work = Path(tmp.name)
                with urllib.request.urlopen(URL + name, timeout=120) as stream:
                    shutil.copyfileobj(stream, tmp, length=2**20)
            if not valid(work):
                raise ValueError(f"SHA-256 mismatch: {name}")
            work.replace(path)
            print("Verified", name, flush=True)
            return path
        except (OSError, ValueError, http.client.HTTPException) as exc:
            if attempt == 4:
                raise
            print(f"Retrying {name}: {type(exc).__name__}", flush=True)
            time.sleep(2 ** (attempt + 1))
        finally:
            if work is not None:
                work.unlink(missing_ok=True)


class Joined(io.RawIOBase):
    """Read the ordered volumes as a single tar without a second 18 GiB copy."""

    def __init__(self, paths):
        self.files = iter(paths)
        self.current = None
        self.sha = hashlib.sha256()
        self.size = 0

    def readable(self):
        return True

    def readinto(self, buf):
        while True:
            if self.current is None:
                path = next(self.files, None)
                if path is None:
                    return 0
                self.current = path.open("rb")
            n = self.current.readinto(buf)
            if n:
                self.sha.update(memoryview(buf)[:n])
                self.size += n
                return n
            self.current.close()
            self.current = None

    def close(self):
        if self.current:
            self.current.close()
        super().close()


def unpack(stream, staging, prefix, expected):
    seen = set()
    with tarfile.open(mode="r|*", fileobj=stream, bufsize=2**20) as tar:
        for m in tar:
            name = PurePosixPath(m.name)
            if (not m.isfile() or not name.is_relative_to(prefix) or ".." in name.parts
                    or "\\" in m.name or ":" in m.name or m.name not in expected):
                raise ValueError(f"Unexpected member: {m.name}")
            target = staging / name
            target.parent.mkdir(exist_ok=True, parents=True)
            with tar.extractfile(m) as src, target.open("xb") as dst:
                sha = hashlib.sha256()
                while chunk := src.read(2**20):
                    dst.write(chunk)
                    sha.update(chunk)
            if sha.hexdigest() != expected[m.name]:
                raise ValueError(f"Incorrect content: {m.name}")
            seen.add(m.name)
    if seen != set(expected):
        raise ValueError(f"Missing members: {set(expected) - seen}")


def install(meta, cache, dest, base, adapters):
    groups = []
    if base:
        groups.append("models/Qwen3.5-9B")
    if adapters:
        groups.extend(("weights/PMM/q35", "weights/senders"))
    for group in groups:
        path = dest / group
        if path.exists() or path.is_symlink() or not path.resolve().is_relative_to(dest):
            raise FileExistsError(f"Use a fresh destination. Refusing to replace {path}")
    with tempfile.TemporaryDirectory(dir=dest) as td:
        tmp = Path(td)
        if base:
            volume = meta["base"]
            raw = Joined(cache / v["name"] for v in volume["parts"])
            with io.BufferedReader(raw, 2**20) as stream:
                unpack(stream, tmp, "models/Qwen3.5-9B", volume["files"])
                while stream.read(2**20):
                    pass
            if raw.sha.hexdigest() != volume["sha256"] or raw.size != volume["bytes"]:
                raise ValueError("Joined tar checksum or length mismatch")
            print("Verified base tar and all original model files")
        if adapters:
            for spec in meta["adapters"]:
                with (cache / spec["name"]).open("rb") as stream:
                    unpack(stream, tmp, "weights", spec["files"])
            print("Verified all eight final adapter packages")
        for group in groups:
            path = dest / group
            path.parent.mkdir(parents=True, exist_ok=True)
            (tmp / group).rename(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Directory for verified downloads")
    parser.add_argument("--dest", type=Path, default=Path.cwd(), help="Fresh checkout or empty directory")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--adapters-only", action="store_true")
    group.add_argument("--base-only", action="store_true")
    parser.add_argument("--offline", action="store_true", help="Read only the local cache")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--jobs", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    cache = args.cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    spec = dict(name="release-files.json", sha256=MANIFEST_SHA256)
    manifest = HERE / spec["name"]
    if not manifest.is_file() or digest(manifest) != MANIFEST_SHA256:
        manifest = obtain(cache, spec, args.offline)
    meta = json.loads(manifest.read_bytes())
    base, adapters = not args.adapters_only, not args.base_only
    requested = (meta["base"]["parts"] if base else []) + (meta["adapters"] if adapters else [])
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda item: obtain(cache, item, args.offline), requested))
    print("All", len(requested), "assets match their SHA-256 values")
    if not args.download_only:
        dest = args.dest.resolve()
        dest.mkdir(parents=True, exist_ok=True)
        install(meta, cache, dest, base, adapters)


if __name__ == "__main__":
    main()
