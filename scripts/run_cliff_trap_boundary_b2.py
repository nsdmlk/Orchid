"""Audit the completed 04B study without fitting any models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import shlex
import subprocess
import tempfile

import numpy as np

from src.cliff_trap_boundary_b_analysis import write_rows
from src.cliff_trap_boundary_b2_archive import (
    ROOT, read_archive, read_csv, require_equal, require_keys, sha256, unique_index,
)
from src.cliff_trap_boundary_b2_handoff import audit_handoff
from src.cliff_trap_boundary_b2_pairing import audit_pairing
from src.cliff_trap_boundary_b2_report import write_report
from src.cliff_trap_boundary_b2_responses import audit_responses


DEFAULT_ARCHIVE = Path("results/cliff_trap_boundary/04B_v1")
DEFAULT_OUTPUT = Path("results/cliff_trap_boundary/04B2_v1")
AUDIT_SOURCE_FILES = (Path("scripts/run_cliff_trap_boundary_b2.py"), *sorted(
    (ROOT / "src").glob("cliff_trap_boundary_b2_*.py"),
), *sorted((ROOT / "tests").glob("test_cliff_trap_boundary_b2_*.py")))


def _verify_frozen_primary(primary: list[dict], archive: Path, rules: dict) -> None:
    path = archive / "analysis/ordinary_k16_primary_runs.csv"
    recorded = unique_index(read_csv(path), lambda r: r["job_id"], "frozen primary runs")
    require_keys(recorded, (row["job_id"] for row in primary), "frozen primary run join")
    for row in primary:
        job_id = row["job_id"]
        fitted, pooled, masks = (row[f"{name}_action"] for name in ("fitted", "pooled", "masked"))
        common = int(rules["common_cutoff"] - row["huber_delta"] > rules["common_cutoff_tie_atol"])
        expected = {
            "learned_action": fitted, "pooled_action": pooled, "masked_action": masks,
            "common_action": common, "updates": row["updates"],
            "pooled_miss": int(pooled != fitted), "masked_miss": int(masks != fitted),
            "common_miss": int(common != fitted),
            "pooled_masked_predictors_disagree": int(pooled != masks),
            "common_masked_predictors_disagree": int(common != masks),
            "common_pooled_predictors_disagree": int(common != pooled),
            "pooled_minus_masked": int(pooled != fitted) - int(masks != fitted),
            "common_minus_masked": int(common != fitted) - int(masks != fitted),
        }
        for name, value in expected.items():
            require_equal(int(recorded[job_id][name]), value, f"{job_id} frozen {name}")
        gaps = {"learned_gap": row["fitted_gap"], "pooled_gap": row["pooled_gap"], "masked_gap": row["masked_gap"]}
        for name, value in {**gaps, "common_cutoff": rules["common_cutoff"]}.items():
            require_equal(float(recorded[job_id][name]), value, f"{job_id} frozen {name}")


def _display(path: Path) -> str:
    path = (ROOT / path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def run(archive: Path, output: Path) -> dict:
    output_abs, source = output.resolve(), archive.resolve()
    if output_abs.is_relative_to(source):
        raise ValueError("audit output must be separate from the archived study")
    if output_abs.exists():
        raise FileExistsError(f"audit needs a fresh output directory: {output}")
    verified = read_archive(source)
    config = verified.protocol["analysis"]
    primary = [row for row in verified.rows if row["arm"] == "primary" and row["updates"] == config["primary_update"]]
    _verify_frozen_primary(primary, source, config)
    output_abs.parent.mkdir(parents=True, exist_ok=True)
    command = shlex.join(["python", "-m", "scripts.run_cliff_trap_boundary_b2",
                          "--archive", str(archive), "--output", str(output)])
    with tempfile.TemporaryDirectory(dir=output_abs.parent, prefix=f".{output_abs.name}-") as folder:
        stage = Path(folder) / "results"
        stage.mkdir()
        pairing = audit_pairing(primary, source / "analysis/ordinary_k16_primary_blocks.csv", config, stage)
        responses = audit_responses(verified.rows, verified.protocol, stage, archive=source)
        handoff = audit_handoff(verified.rows, verified.arrays, source, stage)
        write_rows(stage / "historical_tail_tolerance.csv", verified.historical_checks)
        write_rows(stage / "precision_near_zero.csv", verified.precision_examples)
        input_rows = [{"path": _display(Path(path)), "sha256": digest}
                      for path, digest in sorted(verified.hashes.items())]
        write_rows(stage / "inputs_sha256.csv", input_rows)
        summary = {
            "schema_version": 1, "exploratory": True, "training_updates": 0, "command": command,
            "archive": _display(archive), "git_head": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            ).strip(),
            "python": platform.python_version(), "numpy": np.__version__,
            "source_sha256": {_display(path): sha256(ROOT / path) for path in AUDIT_SOURCE_FILES},
            "input_fingerprints": {"files": len(input_rows), "list": "inputs_sha256.csv",
                                   "list_sha256": sha256(stage / "inputs_sha256.csv")},
            "reconstruction": {**verified.checks, "frozen_primary_rows_reproduced": len(primary)},
            "frozen_primary": verified.published_primary,
            "pairing": pairing, "paired_gap_responses": responses, **handoff,
        }
        write_report(stage / "README.md", summary)
        (stage / "audit.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if output_abs.exists():
            raise FileExistsError(f"audit output already exists: {output}")
        stage.rename(output_abs)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = run(args.archive, args.output)
    print(f"Audited {report['reconstruction']['endpoints']:,} checkpoints and "
          f"{report['natural']['scores_checked']:,} natural scores. Saved results to {args.output}.")


if __name__ == "__main__":
    main()
