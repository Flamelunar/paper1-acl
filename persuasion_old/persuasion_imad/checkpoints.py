from __future__ import annotations

import json
from pathlib import Path

from transformers.trainer_utils import get_last_checkpoint


def resolve_resume_checkpoint(
    requested: str | None,
    output_dir: str | Path,
) -> str | None:
    """Resolve an explicit checkpoint path or the latest checkpoint in output_dir."""
    if requested is None:
        return None

    if requested == "auto":
        checkpoint = get_last_checkpoint(str(output_dir))
        if checkpoint is None:
            return None
        checkpoint_path = Path(checkpoint)
    else:
        checkpoint_path = Path(requested).expanduser()

    if not checkpoint_path.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {checkpoint_path}")
    if not (checkpoint_path / "trainer_state.json").is_file():
        raise ValueError(f"Invalid checkpoint (missing trainer_state.json): {checkpoint_path}")
    return str(checkpoint_path.resolve())


def sync_checkpoint_schedule(
    checkpoint: str | Path,
    *,
    save_steps: int,
    logging_steps: int | None = None,
) -> None:
    """Apply the active save/log schedule before Trainer reloads its saved state."""
    state_path = Path(checkpoint) / "trainer_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["save_steps"] = save_steps
    if logging_steps is not None:
        state["logging_steps"] = logging_steps
    state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
