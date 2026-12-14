"""Build and verify the portable 04D3 review ZIP from an explicit allowlist."""

from __future__ import annotations

import csv
import json
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

from scripts.package_cliff_trap_boundary_c import INVENTORY, _entry, _sha, verify_zip
from scripts.run_cliff_trap_boundary_d3 import ROOT, atomic_json


NAME = "Orchid_04D3_review.zip"
FROZEN = (
    "protocol.json", "protocol.sha256", "resolved_config.json", "forecasts.npz",
    "seed_index.csv", "planned_jobs.csv", "planning.json",
)
RECORDS = (
    "NOTE.md", "AMENDMENTS.json", "PRE_TRAINING_REVISION.json", "TESTS.json",
    "REPRODUCTION.json", "training_status.json",
)
ANALYSIS = (
    "run_index.csv", "endpoints.csv", "head_endpoints.csv", "window_blocks.csv",
    "primary_pairs.csv", "endpoint_cells.csv", "endpoint_contrasts.csv",
    "window_contrasts.csv", "hazard_pairs.csv", "hazard_contrasts.csv",
    "direct_pairs.csv", "direct_contrasts.csv", "unanimity_change_blocks.csv",
    "unanimity_change.csv", "policy_scores.csv", "figure_window.csv", "panel_sources.csv",
    "figure_endpoints.png", "figure_endpoints.pdf", "figure_training_window.png",
    "figure_training_window.pdf", "statistics.json", "verification.json", "predictions.npz",
    "reuse_manifest.json",
)


def _validate(members: dict[str, bytes], protocol: dict) -> None:
    if _sha(members["results/protocol.json"]) != members["results/protocol.sha256"].decode().split()[0]:
        raise ValueError("protocol digest differs")
    for name, expected in protocol["config_sha256"].items():
        if _sha(members[f"results/{name}"]) != expected:
            raise ValueError(f"frozen input differs: {name}")
    for name, expected in protocol["source_sha256"].items():
        if _sha(members[f"code/{name}"]) != expected:
            raise ValueError(f"frozen source differs: {name}")
    for name, expected in json.loads(members["results/REPRODUCTION.json"])["members"].items():
        if _sha(members[f"results/analysis/{name}"]) != expected:
            raise ValueError(f"analysis artifact changed after independent reproduction: {name}")
    receipt = json.loads(members["results/PRE_TRAINING_REVISION.json"])
    if receipt["protocol_sha256"] != _sha(members["results/protocol.json"]):
        raise ValueError("pre-training receipt does not identify the packaged protocol")
    for name, expected in {"seed_index.csv": 50, "planned_jobs.csv": 120,
                           "analysis/run_index.csv": 120, "analysis/primary_pairs.csv": 40}.items():
        if sum(1 for _ in csv.DictReader(StringIO(members[f"results/{name}"].decode()))) != expected:
            raise ValueError(f"unexpected row count: {name}")
    for name, content in members.items():
        if name.endswith((".json", ".csv", ".md")) and (
            str(ROOT).encode() in content or (str(Path.home()) + "/").encode() in content
        ):
            raise ValueError(f"private workspace path in {name}")


def build(root: Path, review: Path, status: Path) -> dict:
    if review.exists() or review.resolve().parent != root.resolve().parent:
        raise ValueError("choose a fresh review directory alongside the study")
    from src.cliff_trap_boundary_d3_design import load_protocol

    protocol = load_protocol(root)
    if protocol["smoke"]:
        raise ValueError("the development smoke run is outside the production review")
    members = {f"results/{name}": (root / name).read_bytes() for name in (*FROZEN, *RECORDS)}
    members.update({f"results/analysis/{name}": (root / "analysis" / name).read_bytes()
                    for name in ANALYSIS})
    members.update({f"code/{name}": (ROOT / name).read_bytes() for name in protocol["source_sha256"]})
    members["GITHUB_STATUS.json"] = status.read_bytes()
    members["README.md"] = b"""# Orchid 04D3 review for Erik and Ilya

Start with the [decision note](results/NOTE.md),
[endpoint figure](results/analysis/figure_endpoints.pdf),
[training-window figure](results/analysis/figure_training_window.pdf)
and [40 primary pairs](results/analysis/primary_pairs.csv).
The target network is scored as a hypothetical policy. The new blocks confirm
the 04D2 question with independent data.

See the [frozen commands and methods](code/docs/cliff_trap_boundary_d3.md),
[frozen protocol](results/protocol.json),
[verification](results/analysis/verification.json), [tests](results/TESTS.json)
and [reproduction](results/REPRODUCTION.json). The matching Orchid checkout
supplies the historical inputs. The compact predictions support analysis without
another training run. The [reuse manifest](results/analysis/reuse_manifest.json)
identifies the first 20 A/D pairs. The [publication status](GITHUB_STATUS.json)
records the exact revisions. SHA256SUMS covers every other member.
"""
    _validate(members, protocol)
    inventory = "".join(f"{_sha(members[name])}  {name}\n" for name in sorted(members)).encode("ascii")
    review.mkdir(parents=True)
    temporary = review / "review.tmp"
    final = review / NAME
    try:
        with ZipFile(temporary, "x") as archive:
            for name, data in sorted(members.items()):
                _entry(archive, name, data)
            _entry(archive, INVENTORY, inventory)
        verify_zip(temporary, set(members))
        temporary.rename(final)
    finally:
        temporary.unlink(missing_ok=True)
    result = verify_zip(final, set(members))
    atomic_json(review / "verification.json", result)
    return result
