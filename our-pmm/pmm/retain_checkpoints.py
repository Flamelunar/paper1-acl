"""Keep the three newest complete training checkpoints in each stage."""

import argparse
import json
from pathlib import Path
import re
import shutil
import time


def prune(stage: Path) -> None:
    if not stage.is_dir():
        return
    checkpoints = sorted(
        (
            path
            for path in stage.iterdir()
            if re.fullmatch(r"step-\d{6,}", path.name)
            and not path.is_symlink()
            and path.is_dir()
            and all(
                (path / filename).is_file()
                for filename in (
                    "adapter_config.json",
                    "adapter_model.safetensors",
                    "optimizer.pt",
                )
            )
        ),
        key=lambda path: int(path.name.removeprefix("step-")),
    )
    protected = stage / "complete.json"
    retained = {path.name for path in checkpoints[-3:]}
    if protected.is_file():
        final_adapter = json.loads(protected.read_text())["adapter"]
        if final_adapter not in retained:
            raise RuntimeError(f"{stage}: final adapter {final_adapter} is outside the latest three")
    for path in checkpoints[:-3]:
        shutil.rmtree(path)
        print(f"Removed old checkpoint {path}", flush=True)
