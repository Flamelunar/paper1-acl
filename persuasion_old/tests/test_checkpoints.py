from pathlib import Path

import pytest

from persuasion_imad.checkpoints import resolve_resume_checkpoint, sync_checkpoint_schedule


def make_checkpoint(output_dir: Path, step: int) -> Path:
    checkpoint = output_dir / f"checkpoint-{step}"
    checkpoint.mkdir()
    (checkpoint / "trainer_state.json").write_text("{}", encoding="utf-8")
    return checkpoint


def test_resume_disabled() -> None:
    assert resolve_resume_checkpoint(None, "unused") is None


def test_auto_resume_uses_latest_checkpoint(tmp_path: Path) -> None:
    make_checkpoint(tmp_path, 50)
    latest = make_checkpoint(tmp_path, 100)

    assert resolve_resume_checkpoint("auto", tmp_path) == str(latest.resolve())


def test_auto_resume_without_checkpoint_starts_fresh(tmp_path: Path) -> None:
    assert resolve_resume_checkpoint("auto", tmp_path) is None


def test_explicit_checkpoint_is_validated(tmp_path: Path) -> None:
    checkpoint = make_checkpoint(tmp_path, 50)
    assert resolve_resume_checkpoint(str(checkpoint), tmp_path) == str(checkpoint.resolve())


def test_missing_explicit_checkpoint_fails(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="does not exist"):
        resolve_resume_checkpoint(str(tmp_path / "checkpoint-50"), tmp_path)


def test_checkpoint_without_trainer_state_fails(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint-50"
    checkpoint.mkdir()
    with pytest.raises(ValueError, match="trainer_state.json"):
        resolve_resume_checkpoint(str(checkpoint), tmp_path)


def test_sync_checkpoint_schedule_overrides_saved_values(tmp_path: Path) -> None:
    checkpoint = make_checkpoint(tmp_path, 50)
    (checkpoint / "trainer_state.json").write_text(
        '{"save_steps": 500, "logging_steps": 10}', encoding="utf-8"
    )

    sync_checkpoint_schedule(checkpoint, save_steps=50, logging_steps=5)

    assert (checkpoint / "trainer_state.json").read_text(encoding="utf-8") == (
        '{\n  "save_steps": 50,\n  "logging_steps": 5\n}\n'
    )
