"""Assemble and verify the portable 04D2 review ZIP."""

from __future__ import annotations

import argparse
import csv
import json
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

from scripts.package_cliff_trap_boundary_c import INVENTORY, _entry, _sha, verify_zip
from scripts.run_cliff_trap_boundary_d import ROOT, write_json
from scripts.run_cliff_trap_boundary_d2 import BOUNDARY, OUTPUT, SOURCE_FILES, source_identity


NAME = "Orchid_04D2_review.zip"
TESTS = ("tests/test_cliff_trap_boundary_d2.py",)
RESULTS = (
    "NOTE.md", "04D_CAPTIONS.md", "settings.json", "verification.json", "code_provenance.json",
    "input_identity.csv", "TESTS.json", "REPRODUCTION.json",
    "figure_04D2_readouts.pdf", "figure_04D2_readouts.png", "panel_sources.csv",
    "figure_paired_values.csv", "figure_unanimity.csv",
    "primary_pairs.csv", "primary_intervals.csv", "cell_summaries.csv",
    "matched_long_pairs.csv", "matched_long_cells.csv", "matched_long_change_blocks.csv", "matched_long_changes.csv",
    "network_readouts.csv", "network_head_gaps.csv", "training_diagnostics.csv",
    "04c_shard_hashes.csv", "geometry_blocks.csv", "geometry_cells.csv", "hybrid_blocks.csv", "hybrid_cells.csv",
    "huber1_dqn_scope.csv", "primary_exposure_heads.csv", "primary_exposure_summary.csv", "capacity.csv",
    "b_readout_blocks.csv", "b_readout_cells.csv", "b_readout_profiles.csv", "b_readout_primary.csv",
    "b_readout_input_hashes.csv",
)
REQUIRED_ROWS = {
    "primary_pairs.csv": 20, "network_readouts.csv": 1980, "network_head_gaps.csv": 19800,
    "primary_exposure_heads.csv": 200, "capacity.csv": 270, "04c_shard_hashes.csv": 540,
    "b_readout_blocks.csv": 732, "figure_paired_values.csv": 60, "figure_unanimity.csv": 12,
}


def validate(members: dict[str, bytes]) -> None:
    verification = json.loads(members["results/verification.json"])
    tests = json.loads(members["results/TESTS.json"])
    reproduction = json.loads(members["results/REPRODUCTION.json"])
    if verification["training_updates"] != 0 or not reproduction["identical"]:
        raise ValueError("review requires a training-free, reproducible audit")
    if not (tests["suite"]["passed"] and tests["focused"]["passed"] and tests["ruff"]["passed"]):
        raise ValueError("review requires the successful suite, focused tests and Ruff check")
    for name, expected in REQUIRED_ROWS.items():
        actual = sum(1 for _ in csv.DictReader(StringIO(members[f"results/{name}"].decode())))
        if actual != expected:
            raise ValueError(f"{name}: {actual} rows rather than {expected}")
    for name, digest in verification["numeric_table_sha256"].items():
        if _sha(members[f"results/{name}"]) != digest:
            raise ValueError(f"result table changed since verification: {name}")
    for name, data in members.items():
        if name.endswith((".json", ".md", ".csv")) and (
            str(ROOT).encode() in data or (str(Path.home()) + "/").encode() in data
        ):
            raise ValueError(f"machine-specific path in {name}")


def package(results: Path, review: Path, status: Path) -> dict:
    if review.exists() or results.resolve().parent != review.resolve().parent or results.resolve() == review.resolve():
        raise ValueError("choose a fresh review directory alongside the result directory")
    members = {f"results/{name}": (results / name).read_bytes() for name in RESULTS}
    sources = {name: (ROOT / name).read_bytes() for name in (*SOURCE_FILES, *TESTS)}
    analysis = json.loads(members["results/code_provenance.json"])
    for name, fields in analysis["files"].items():
        if _sha(sources[name]) != fields["sha256"]:
            raise ValueError(f"source changed since the analyzed run: {name}")
    members.update({f"code/{name}": data for name, data in sources.items()})
    members["CODE_AT_PACKAGING.json"] = (json.dumps(source_identity(), indent=2) + "\n").encode("utf-8")
    members["GITHUB_STATUS.json"] = status.read_bytes()
    members["README.md"] = b"""# Orchid 04D2 review for Erik and Ilya

The saved Huber 1 target readout matched each head's empirical solution more
closely and was unanimously wrong on more high-risk blocks. The selected
policy and the corresponding expected loss were unchanged in the primary
comparison. Wider cutoffs also show gains in agreement on correct starts.

Start with the [decision note](results/NOTE.md), [paired figure](results/figure_04D2_readouts.pdf),
and [primary blocks](results/primary_pairs.csv). The separate 04D captions are
clarifications. The published 04D evidence remains primary.

From the matching Orchid checkout, use the same archived numerical environment.
Setting the math thread counts to one reproduces the environment used here.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -p 'test_cliff_trap_boundary_d2*.py' -v
python -m unittest discover -s tests -v
python -m scripts.run_cliff_trap_boundary_d2 --output results/cliff_trap_boundary/04D2_regenerated --compare-tables results/cliff_trap_boundary/04D2_v1
```

[Settings](results/settings.json), [test evidence](results/TESTS.json),
[regeneration](results/REPRODUCTION.json), [audit](results/verification.json),
[source identity](CODE_AT_PACKAGING.json) and [publication status](GITHUB_STATUS.json)
record the checks and dependencies. SHA256SUMS covers every other member.
"""
    validate(members)
    inventory = "".join(f"{_sha(members[name])}  {name}\n" for name in sorted(members)).encode("ascii")
    review.mkdir(parents=True)
    temporary, path = review / "review.tmp", review / NAME
    try:
        with ZipFile(temporary, mode="x") as archive:
            for name, data in sorted(members.items()):
                _entry(archive, name, data)
            _entry(archive, INVENTORY, inventory)
        verify_zip(temporary, set(members))
        temporary.rename(path)
    finally:
        temporary.unlink(missing_ok=True)
    checked = verify_zip(path, set(members))
    write_json(review / "verification.json", checked)
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=OUTPUT)
    parser.add_argument("--review", type=Path, default=BOUNDARY / "04D2_review_v1")
    parser.add_argument("--github-status", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(package(args.results, args.review, args.github_status), indent=2))


if __name__ == "__main__":
    main()
