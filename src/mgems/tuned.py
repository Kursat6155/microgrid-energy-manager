"""Single source of tuned controller defaults.

The tuning scripts write ``results/tuned_parameters.json`` and copy the same
payload into package data (``src/mgems/tuned_parameters.json``). Controllers
load their defaults from that package file, so the tuning result and the
benchmark defaults cannot silently diverge.
"""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path


def load_tuned_parameters() -> dict:
    resource = resources.files("mgems").joinpath("tuned_parameters.json")
    with resource.open("r", encoding="utf-8") as handle:
        return json.load(handle)


TUNED_PARAMETERS = load_tuned_parameters()


def save_tuned_parameters(payload: dict, results_dir: Path, package_dir: Path) -> None:
    """Write the shared tuned-parameters JSON to results and package data."""
    text = json.dumps(payload, indent=2) + "\n"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "tuned_parameters.json").write_text(text, encoding="utf-8")
    package_dir.mkdir(parents=True, exist_ok=True)
    (package_dir / "tuned_parameters.json").write_text(text, encoding="utf-8")


def update_tuned_parameters(section: str, values: dict, root: Path) -> dict:
    """Update one section in results/tuned_parameters.json and mirror to package."""
    results_path = root / "results" / "tuned_parameters.json"
    package_path = root / "src" / "mgems" / "tuned_parameters.json"
    if results_path.exists():
        payload = json.loads(results_path.read_text(encoding="utf-8"))
    elif package_path.exists():
        payload = json.loads(package_path.read_text(encoding="utf-8"))
    else:
        payload = {}
    payload[section] = values
    save_tuned_parameters(payload, root / "results", root / "src" / "mgems")
    return payload
