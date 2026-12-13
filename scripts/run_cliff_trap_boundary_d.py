"""Audit the completed Cliff-Trap studies and render the 04D figures without training."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

from src.cliff_trap_boundary_d_figures import render, write_rows


ROOT = Path(__file__).resolve().parents[1]
BOUNDARY = Path("results/cliff_trap_boundary")
DEFAULTS = {
    "pilot": Path("results/cliff_trap_pilot"),
    "fixed": Path("results/fixed_replay/cliff_trap_v1"),
    "counting": Path("results/counting_reference/cliff_trap_v1"),
    "confirmation": Path("results/confirmation/cliff_trap_v1"),
    "04a": BOUNDARY / "04A_v1",
    "04b": BOUNDARY / "04B_v1",
    "04b2": BOUNDARY / "04B2_v1",
    "04c": BOUNDARY / "04C_v1",
}
OUTPUT = BOUNDARY / "04D_v1"
MODULE = "scripts.run_cliff_trap_boundary_d"
SOURCE_FILES = (
    "scripts/run_cliff_trap_boundary_d.py",
    "scripts/package_cliff_trap_boundary_d.py",
    "src/cliff_trap_boundary_d_c.py",
    "src/cliff_trap_boundary_d_b.py",
    "src/cliff_trap_boundary_d_b_archive.py",
    "src/cliff_trap_boundary_d_companion.py",
    "src/cliff_trap_boundary_d_figures.py",
    "src/cliff_trap_boundary_d_note.py",
    "docs/cliff_trap_boundary_d.md",
)
INPUT_IDENTITIES = {
    "pilot": (("manifest.json",), "Online pilot; 48 run histories at the final checkpoint"),
    "fixed": (("manifest.json", "runs.csv", "evaluations.csv", "predictions.npz"),
              "Task 01 fixed replay; one history per dataset, two games for a constructed history"),
    "counting": (("manifest.json",), "Task 02; archive-specific counting and scoring keys"),
    "confirmation": (("PROTOCOL.md", "protocol.json", "analysis/run_index.csv", "manifest.json"),
                     "Task 03; panel, hazard, paired seed and cutoff retain their original roles"),
    "04a": (("audit.json", "switches.csv", "NOTE.md"), "Ideal boundary and historical reconstruction"),
    "04b": (("protocol.json", "protocol.sha256", "analysis_provenance.json", "run_index.csv"),
            "Frozen cutoff study and recorded validation amendment"),
    "04b2": (("audit.json", "inputs_sha256.csv"), "Exploratory paired forecast and gap audit"),
    "04c": (("protocol.json", "protocol.sha256", "AMENDMENTS.json", "resolved_config.json",
             "run_index.csv", "analysis/endpoints.csv", "analysis/per_head_start.csv"),
            "Frozen size study with independent base blocks and linked continuations"),
}

PANEL_SOURCES = (
    ("1A", "Covered starts and errors", "figure_1_primary.csv", "c_primary_blocks.csv; c_cells.csv",
     "04C / high-risk N=3200 at 3000 updates", "20 base blocks; coverage numerator and denominator are separate"),
    ("1B", "Size at true hazard .020", "figure_1_size.csv", "c_cells.csv; c_growth_blocks.csv",
     "04C / all high-risk blocks, 3000 updates", "20 paired blocks per size"),
    ("1C", "Size at true hazard .005", "figure_1_size.csv", "c_cells.csv",
     "04C / low-risk subset, 3000 updates", "10 paired blocks per size"),
    ("1D", "Joint ideal event and fitted intersection", "c_joint_evidence.csv", "c_evidence_blocks.csv; c_theory.csv",
     "04C / same unique masked rows, high-risk games", "20 blocks per size; analytical probabilities have no fitted learner"),
    ("2A–B", "Checkpoint trajectories for G", "figure_2_trajectories.csv; figure_2_checkpoints.csv",
     "c_continuation_endpoints.csv", "04C / long high-risk N=3200 blocks", "Same 10 blocks at all budgets"),
    ("2C–D", "Errors at each agreement threshold", "figure_2_checkpoints.csv",
     "c_continuation_endpoints.csv; c_continuation_pairs.csv", "04C / long high-risk N=3200 blocks",
     "Counts over all 10 blocks"),
    ("2E–F", "True loss and per-head gap error", "figure_2_checkpoints.csv",
     "c_continuation_endpoints.csv", "04C / long high-risk N=3200 blocks",
     "Block means; head errors first aggregated within fit"),
    ("3A", "Population and empirical ideal boundaries", "B_boundaries.csv", "04A/cutoff_curve.csv; 04A/switches.csv",
     "04A / four active-state ideal solves", "Theory; no fitted observations"),
    ("3B–C, 3E–F", "Constructed cutoff grid and fitting errors", "figure_3_gaps.csv",
     "B_cutoff_blocks.csv; B_controlled_response_blocks.csv", "04B / k=16 of 800, 3000 updates",
     "20 blocks at each cutoff in each mask design; shaded P10–P90"),
    ("3D", "Forecast misses", "figure_3_misses.csv", "B_forecast_summary.csv",
     "04B and exploratory 04B2 / ordinary masks, k=16 of 800", "20 profiles of six dependent cutoffs"),
    ("S1", "Counting by observed evidence and true hazard", "companion_counting_plot.csv",
     "companion_counting_comparisons.csv", "Pilot final episode and natural fixed replay",
     "One observed history per run or dataset; availability shown explicitly"),
)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def compare_tables(reference: Path, produced: Path, filenames: list[str]) -> dict:
    missing = [name for name in filenames if not (reference / name).is_file()]
    changes = [name for name in filenames if name not in missing
               and sha256(produced / name) != sha256(reference / name)]
    return {"identical": not (missing or changes), "compared": len(filenames) - len(missing),
            "missing": missing, "changed": changes}


def check_locations(roots: dict[str, Path], output: Path) -> None:
    resolved = output.resolve()
    for key, directory in roots.items():
        archive = directory.resolve()
        if not archive.is_dir():
            raise FileNotFoundError(f"{key} archive directory is missing")
        if (resolved == archive or resolved.is_relative_to(archive)
                or archive.is_relative_to(resolved)):
            raise ValueError(f"output overlaps the {key} archive")
    if output.exists():
        raise FileExistsError(f"choose a fresh output directory: {output.name}")


def _input_identity(roots):
    rows = []
    for key, (files, unit) in INPUT_IDENTITIES.items():
        for name in files:
            target = roots[key] / name
            rows.append({"archive": key, "file": name, "sha256": sha256(target),
                         "bytes": target.stat().st_size, "scope": unit})
    return rows


def source_identity() -> dict:
    files = list(SOURCE_FILES) + sorted(str(path.relative_to(ROOT))
                                       for path in (ROOT / "tests").glob("test_cliff_trap_boundary_d*.py"))
    status = git("status", "--porcelain", "--untracked-files=all", "--", *files)
    relevant = {}
    for name in files:
        path = ROOT / name
        if not path.is_file():
            continue
        blob = subprocess.run(["git", "show", f"HEAD:{name}"], cwd=ROOT,
                              capture_output=True, check=False)
        actual = sha256(path)
        committed = hashlib.sha256(blob.stdout).hexdigest() if blob.returncode == 0 else None
        relevant[name] = {"sha256": actual, "sha256_at_head": committed, "differs": actual != committed}
    pending = "".join(f"{record['sha256']}  {name}\n" for name, record in relevant.items()
                      if record["differs"])
    return {"head": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
            "status_for_04D_sources": status, "files": relevant,
            "uncommitted_content_inventory_sha256": hashlib.sha256(pending.encode()).hexdigest()
            if pending else None}


def _sanitized(text, roots):
    for key, root in roots.items():
        text = text.replace(str(root.resolve()), f"[{key}]")
    return text.replace(str(ROOT), "[Orchid]")


def _write_panel_mapping(output):
    keys = ("panel", "statistic", "figure_table", "support_table", "original_source", "independent_unit")
    rows = [dict(zip(keys, panel, strict=True)) for panel in PANEL_SOURCES]
    for row in rows:
        for name in (row["figure_table"] + "; " + row["support_table"]).split("; "):
            if "/" not in name and not (output / name).is_file():
                raise FileNotFoundError(f"panel {row['panel']} is missing {name}")
    write_rows(output / "panel_sources.csv", rows)


def _archive_hash_map(roots):
    return {(row["archive"], row["file"]): row["sha256"] for row in _input_identity(roots)}


def run(roots: dict[str, Path], output: Path, compare: Path | None = None) -> dict:
    from src.cliff_trap_boundary_d_b import run_b
    from src.cliff_trap_boundary_d_c import run_c
    from src.cliff_trap_boundary_d_companion import run_companion
    from src.cliff_trap_boundary_d_note import write_note

    check_locations(roots, output)
    output.mkdir(parents=True)
    initial = _input_identity(roots)
    write_rows(output / "input_identity.csv", initial)
    identity = {(row["archive"], row["file"]): row["sha256"] for row in initial}
    config = {
        "schema_version": 1,
        "purpose": "Training-free audit of completed constant-loss studies",
        "training_updates": 0,
        "command": f"python -m {MODULE} --output {OUTPUT.as_posix()}",
        "input_root_arguments": {name: path.as_posix() for name, path in DEFAULTS.items()},
        "root_selection": {name: {"override": path.resolve() != (ROOT / DEFAULTS[name]).resolve()}
                           for name, path in roots.items()},
        "environment": {"python": platform.python_version(), "system": platform.system(),
                        "machine": platform.machine(), "packages": {
                            name: version(name) for name in ("numpy", "torch", "matplotlib", "pandas", "PyYAML")
                        }},
        "primary": {"study": "04C", "architecture": "dqn", "p": .020, "N": 3200, "updates": 3000,
                    "contrast": "Huber 1 minus Huber 20 wrong unanimity", "blocks": 20,
                    "bootstrap_seed": 2026121404, "bootstrap_draws": 20000},
        "decision_rule": "Argmax of saved Q mean in archived precision. Exact fitted ties choose safe. "
                         "Head agreement is the vote share for that action. Use frozen ideal tolerances separately.",
        "scope": "No refits, new online trajectories or new Pareto comparisons.",
    }
    write_json(output / "settings.json", config)
    write_json(output / "code_provenance.json", source_identity())
    try:
        summary = {
            "04C": run_c(roots["04c"], output, development_roots={
                "fixed": roots["fixed"], "confirmation": roots["confirmation"], "04A": roots["04a"],
                "04B": roots["04b"], "04B2": roots["04b2"]}),
            "04A_04B_04B2": run_b(roots["04a"], roots["04b"], roots["04b2"], output, fixed=roots["fixed"]),
            "companion": run_companion(roots["pilot"], roots["fixed"], roots["counting"],
                                       roots["confirmation"], output, boundary_a=roots["04a"]),
        }
        render(output)
        _write_panel_mapping(output)
        write_note(output, summary)
        if _archive_hash_map(roots) != identity:
            raise ValueError("an archival identity file changed during analysis")
        tables = sorted(path.name for path in output.glob("*.csv"))
        # Reused archive writers preserve CRLF for their internal byte comparisons.
        # Publish only the new copies with LF, after those comparisons have passed.
        for name in tables:
            path = output / name
            contents = path.read_bytes()
            if b"\r\n" in contents:
                path.write_bytes(contents.replace(b"\r\n", b"\n"))
        verification = {"archive_identity_files_unchanged": len(identity),
                        "numeric_and_source_tables": len(tables),
                        "source_table_sha256": {name: sha256(output / name) for name in tables},
                        "input_audits": summary}
        if compare is not None:
            verification["regeneration"] = compare_tables(compare, output, tables)
        write_json(output / "verification.json", verification)
        if compare is not None and not verification["regeneration"]["identical"]:
            raise ValueError("regenerated CSV tables differ; see verification.json")
    except (OSError, ValueError, AssertionError, KeyError, RuntimeError) as error:
        write_json(output / "failure.json", {"error": type(error).__name__,
                                            "message": _sanitized(str(error), roots)})
        raise
    return {"output": output.name, "csv_tables": len(tables),
            "regeneration": verification.get("regeneration")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, location in DEFAULTS.items():
        parser.add_argument(f"--{name}", type=Path, default=location, help=f"input root (default {location})")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="fresh results directory")
    parser.add_argument("--compare-tables", type=Path, metavar="PRIOR_OUTPUT",
                        help="run the same analysis and require byte-identical CSVs to the prior output")
    args = parser.parse_args()
    roots = {key: getattr(args, key) for key in DEFAULTS}
    print(json.dumps(run(roots, args.output, args.compare_tables), indent=2))


if __name__ == "__main__":
    main()
