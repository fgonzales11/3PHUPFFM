"""The networks offered by the web viewer: those of `web/feeders.json`, and the generated
sets of `web/generated.json`, each with networks 000 to 009. src/shared/scenario.ts makes
the same list."""
from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[2]


class Entry(NamedTuple):
    name: str
    label: str
    category: str
    subset: str
    path: Path | None       # None for an imported network
    geographic: bool        # longitude and latitude; otherwise local x/y in km


def _read(name):
    return json.loads((ROOT / "web" / name).read_text())


def _entries():
    listed = [Entry(**{**row, "path": ROOT / row["path"]}) for row in _read("feeders.json")]
    yield from listed
    names = {entry.name for entry in listed}
    for row in _read("generated.json"):
        for number in range(10):
            name = f"{row['name']}_{number:03d}"
            if name not in names:
                yield Entry(name, name, "Generated", row["subset"], ROOT / "networks" / "synthetic_v05" / f"{name}.pkl", False)


FEEDERS = {entry.name: entry for entry in _entries()}
CHECKPOINT = ROOT / "model" / "checkpoints" / "3phupffm-v0.4.0rc2.pt"
PRESETS = _read("presets.json")
MAX_LOAD, MAX_SOLAR = 10.0, 2.0
