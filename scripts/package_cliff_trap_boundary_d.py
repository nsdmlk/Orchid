"""Build and reopen a compact review ZIP for the constant-loss audit."""

from __future__ import annotations

import argparse
import csv
import json
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

from scripts.package_cliff_trap_boundary_c import INVENTORY, _entry, _sha, verify_zip
from scripts.run_cliff_trap_boundary_d import BOUNDARY, OUTPUT, ROOT, SOURCE_FILES, source_identity, write_json


NAME = "Orchid_04D_review.zip"
ARCHIVE_04C = ("PROTOCOL.md", "AMENDMENTS.json", "resolved_config.json", "protocol.sha256")
RESULT_FILES = (
    "NOTE.md", "settings.json", "verification.json", "code_provenance.json",
    "input_identity.csv", "panel_sources.csv", "TESTS.json", "REPRODUCTION.json",
    "figure_1_evidence.pdf", "figure_1_evidence.png", "figure_1_primary.csv", "figure_1_size.csv",
    "figure_2_continuation.pdf", "figure_2_continuation.png", "figure_2_trajectories.csv",
    "figure_2_checkpoints.csv", "figure_3_boundaries.pdf", "figure_3_boundaries.png",
    "figure_3_gaps.csv", "figure_3_misses.csv",
    "c_cells.csv", "c_vote_counts.csv", "c_primary_endpoints.csv", "c_primary_blocks.csv",
    "c_primary_summary.csv", "c_growth_blocks.csv", "c_budget_contrasts.csv", "c_continuation_endpoints.csv",
    "c_continuation_cells.csv", "c_continuation_pairs.csv", "c_continuation_summary.csv",
    "c_consumption_coverage.csv", "c_exposure_heads.csv", "c_exposure_ranges.csv", "c_evidence_blocks.csv",
    "c_ideal_and_baseline_cells.csv", "c_theory.csv", "c_joint_evidence.csv", "c_equal_draws.csv",
    "c_hazard_pairs.csv", "c_hazard_counts.csv", "c_hazard_sensitivity.csv", "c_run_index.csv",
    "c_dataset_index.csv", "c_policy_lattice.csv", "c_verification.json",
    "B_boundaries.csv", "B_switch_checks.csv", "B_cutoff_blocks.csv", "B_cutoff_cells.csv",
    "B_forecast_summary.csv", "B_forecast_blocks.csv", "B_forecast_decisions.csv", "B_forecast_by_cutoff.csv",
    "B_forecast_mismatch_matrix.csv", "B_controlled_response_summary.csv", "B_controlled_response_blocks.csv",
    "B_controlled_block_influence.csv", "B_mask_replacement_summary.csv", "B_mask_replacement_blocks.csv",
    "B_continuation_response_summary.csv", "B_continuation_response_blocks.csv",
    "B_crossing_brackets.csv", "B_crossing_groups.csv", "B_crossing_summary.csv",
    "B_fixed_mse_mismatches.csv", "B_event_sweep_blocks.csv", "B_event_sweep_cells.csv",
    "B_natural_sweep_blocks.csv", "B_natural_sweep_cells.csv", "B_replay_order_blocks.csv",
    "B_replay_order_cases.csv", "B_historical_tail_tolerance.csv", "B_rounding_amendment.json", "B_input_hashes.csv",
    "companion_counting.pdf", "companion_counting.png", "companion_counting_comparisons.csv",
    "companion_counting_plot.csv", "companion_counting_summary.csv", "companion_input_hashes.csv",
    "companion_online_final.csv", "companion_online_fresh_pairs.csv", "companion_online_summary.csv",
)
TEST_FILES = (
    "tests/test_cliff_trap_boundary_d.py",
    "tests/test_cliff_trap_boundary_d_b.py",
    "tests/test_cliff_trap_boundary_d_c.py",
    "tests/test_cliff_trap_boundary_d_companion.py",
)
REQUIRED_ROWS = {
    "c_dataset_index.csv": 90, "c_run_index.csv": 540, "c_primary_blocks.csv": 20,
    "c_primary_endpoints.csv": 60, "c_primary_summary.csv": 1, "c_growth_blocks.csv": 20,
    "c_exposure_heads.csv": 1800, "c_policy_lattice.csv": 32,
    "B_cutoff_blocks.csv": 360, "B_controlled_response_blocks.csv": 40,
    "B_historical_tail_tolerance.csv": 20, "companion_online_final.csv": 260,
    "companion_counting_comparisons.csv": 228,
}


def validate_members(members: dict[str, bytes]) -> None:
    for file, count in REQUIRED_ROWS.items():
        actual = sum(1 for _ in csv.DictReader(StringIO(members[f"results/{file}"].decode("utf-8"))))
        if actual != count:
            raise ValueError(f"{file} has {actual} rows; expected {count}")
    tested = json.loads(members["results/TESTS.json"])
    reproduced = json.loads(members["results/REPRODUCTION.json"])
    if not tested["suite"]["passed"] or not reproduced["identical"]:
        raise ValueError("review requires a passing full suite and verified CSV regeneration")
    identity = json.loads(members["results/verification.json"])["source_table_sha256"]
    for name, digest in identity.items():
        if _sha(members[f"results/{name}"]) != digest:
            raise ValueError(f"result table digest changed: {name}")
    for name, data in members.items():
        if name.endswith((".json", ".md", ".csv", ".txt", ".sha256")) and (
                str(ROOT).encode() in data or (str(Path.home()) + "/").encode() in data):
            raise ValueError(f"machine-specific path in {name}")


def package(results: Path, review: Path, prior_04c: Path, github_status: Path) -> dict:
    if review.exists() or review.resolve().parent != results.resolve().parent:
        raise ValueError("choose a fresh review directory alongside the results")
    members = {f"results/{name}": (results / name).read_bytes() for name in RESULT_FILES}
    members.update({f"prior_04C/{name}": (prior_04c / name).read_bytes() for name in ARCHIVE_04C})
    members.update({f"code/{name}": (ROOT / name).read_bytes() for name in (*SOURCE_FILES, *TEST_FILES)})
    members["GITHUB_STATUS.json"] = github_status.read_bytes()
    current = source_identity()
    archived = json.loads(members["results/code_provenance.json"])
    for name, record in archived["files"].items():
        if _sha(members[f"code/{name}"]) != record["sha256"]:
            raise ValueError(f"code changed since analysis: {name}")
    members["CODE_AT_PACKAGING.json"] = (json.dumps(current, indent=2) + "\n").encode("utf-8")
    members["README.md"] = b"""# Orchid 04D review for Erik and Ilya

Huber 1 produced wrong unanimous DQN starts under the same fixed replay that
produced none with Huber 20. Every head at the primary endpoint trained on
distinct catastrophes. The fixed-budget size trend remains uncertain. The sampled
table better approximated the loss-specific target with more updates, while the
matched DQN responses varied across agreement thresholds.

Start with [the decision note](results/NOTE.md), then the three figures and
[their source mapping](results/panel_sources.csv). The primary and continuation
block tables contain the paired observations behind the headline comparisons.
The figures and CSVs can be reviewed without the full training archive.

Regenerate with the matching Orchid checkout and the original archives.

```bash
python -m unittest discover -s tests -v
python -m scripts.run_cliff_trap_boundary_d --output results/cliff_trap_boundary/04D_regenerated --compare-tables results/cliff_trap_boundary/04D_v1
```

[Settings](results/settings.json), [verification](results/verification.json),
[source hashes](CODE_AT_PACKAGING.json), and [GitHub status](GITHUB_STATUS.json)
identify the environment, archived inputs, code and publication. This ZIP uses
portable paths. SHA256SUMS covers every other member.
"""
    validate_members(members)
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
    report = verify_zip(path, set(members))
    write_json(review / "verification.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=OUTPUT)
    parser.add_argument("--review", type=Path, default=BOUNDARY / "04D_review_v1")
    parser.add_argument("--04c", dest="prior_04c", type=Path, default=BOUNDARY / "04C_v1")
    parser.add_argument("--github-status", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(package(args.results, args.review, args.prior_04c, args.github_status), indent=2))


if __name__ == "__main__":
    main()
