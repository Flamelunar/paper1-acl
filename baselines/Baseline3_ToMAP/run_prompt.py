"""Compatibility entry point for the shared four-round ToMAP-Prompt run."""
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from run_prompts import main
    main("tomap")
