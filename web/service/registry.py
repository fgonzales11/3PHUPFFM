"""The feeders offered by the web viewer, from `web/feeders.json`."""
from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[2]


class Entry(NamedTuple):
    name: str
    label: str
    group: str
    path: Path
    geographic: bool        # longitude and latitude; otherwise local x/y in km


FEEDERS = {
    row["name"]: Entry(**{**row, "path": ROOT / row["path"]})
    for row in json.loads((ROOT / "web" / "feeders.json").read_text())
}
CHECKPOINT = ROOT / "model" / "checkpoints" / "3phupffm-v0.4.0rc2.pt"
PRESETS = json.loads((ROOT / "web" / "presets.json").read_text())
MAX_LOAD, MAX_SOLAR = 10.0, 2.0
