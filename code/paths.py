"""Folders used by every script. FOUL_OUT, FOUL_DATA and FOUL_RAW override the defaults."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("FOUL_DATA", ROOT / "data"))  # derived data supplied with the repository
RESULTS = ROOT / "results"  # results reported in the article
OUT = Path(os.environ.get("FOUL_OUT", ROOT / "out"))  # results of a new run
RAW = Path(os.environ.get("FOUL_RAW", ROOT / "raw"))  # public source files, downloaded by the reader


def save(name, result):
    """Write one result to OUT/name as JSON."""
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(f"wrote {path}", flush=True)


def load(name):
    """Read OUT/name if a new run has produced it, otherwise the supplied results/name."""
    path = OUT / name
    return json.loads((path if path.exists() else RESULTS / name).read_text())
