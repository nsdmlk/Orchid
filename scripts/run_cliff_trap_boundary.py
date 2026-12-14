"""Run the training-free 04A Cliff-Trap boundary checks and archive audits."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import shlex
import subprocess

import numpy as np

from src.cliff_trap_boundary_checks import run_checks
from src.cliff_trap_boundary_fixed import run_fixed


ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = (
    "docs/cliff_trap.md", "src/envs/tabular_mdps.py", "src/envs/reward_noise.py",
    "src/agents/bootstrapped_dqn.py", "src/oracle.py", "src/fixed_replay.py",
    "src/fixed_replay_eval.py", "scripts/run_cliff_trap_fixed_replay.py",
    "scripts/run_cliff_trap.py",
    "scripts/run_cliff_trap_boundary.py", "src/cliff_trap_boundary.py",
    "src/cliff_trap_boundary_numeric.py", "src/cliff_trap_boundary_checks.py",
    "src/cliff_trap_boundary_fixed.py", "src/cliff_trap_boundary_online.py",
)


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    return str(resolved.relative_to(ROOT) if resolved.is_relative_to(ROOT) else resolved)


def _hashes(paths) -> dict[str, str]:
    return {
        _display_path(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted({Path(path).resolve() for path in paths})
    }


def _audit(name, required: tuple[Path, ...], function, missing: dict) -> dict | None:
    absent = [_display_path(path) for path in required if not path.is_file()]
    if absent:
        missing[name] = absent
        return None
    try:
        return function()
    except FileNotFoundError as error:
        if error.filename is None:
            raise
        missing[name] = [_display_path(Path(error.filename))]
        return None


def _run_online(confirmation: Path, counting: Path, output: Path) -> dict:
    from src.cliff_trap_boundary_online import run_online

    return run_online(confirmation, counting, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", type=Path, default=Path("results/fixed_replay/cliff_trap_v1"))
    parser.add_argument("--counting", type=Path, default=Path("results/counting_reference/cliff_trap_v1"))
    parser.add_argument("--confirmation", type=Path, default=Path("results/confirmation/cliff_trap_v1"))
    parser.add_argument("--output", type=Path, required=True, help="Fresh 04A results directory")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output directory already exists: {args.output}")

    source_paths = [ROOT / name for name in SOURCE_FILES]
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    args.output.mkdir(parents=True)
    numeric = run_checks(args.output)
    missing = {}
    fixed_files = tuple(args.fixed / name for name in ("manifest.json", "runs.csv", "evaluations.csv", "predictions.npz"))
    fixed = _audit("fixed_replay", fixed_files, lambda: run_fixed(args.fixed, args.output), missing)
    confirmation_files = tuple(args.confirmation / name for name in ("PROTOCOL.md", "protocol.json", "analysis/run_index.csv"))
    online = _audit("confirmation", confirmation_files,
                    lambda: _run_online(args.confirmation, args.counting, args.output), missing)

    inputs = []
    for result in (fixed, online):
        if result is not None:
            inputs.extend(Path(path) for path in result.pop("input_paths", []))
    if fixed is not None:
        inputs.extend(fixed_files)
    if online is not None:
        inputs.extend(confirmation_files)
        related_sources = ("src/counting_reference.py", "scripts/analyze_cliff_trap_confirmation.py")
        source_paths.extend(ROOT / name for name in related_sources if (ROOT / name).is_file())

    command = shlex.join([
        "python", "-m", "scripts.run_cliff_trap_boundary", "--fixed", str(args.fixed),
        "--counting", str(args.counting), "--confirmation", str(args.confirmation), "--output", str(args.output),
    ])
    result = {
        "schema_version": 1, "command": command, "head": head,
        "python": platform.python_version(), "numpy": np.__version__,
        "training_updates": 0, "source_sha256": _hashes(source_paths),
        "archive_sha256": _hashes(inputs), "missing_inputs": missing,
        "numerical_boundary": numeric, "fixed_replay": fixed, "confirmation": online,
    }
    (args.output / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified {numeric['fixed_point_grid']['checked_solutions']} numerical backups.")
    if missing:
        print(f"Archive paths unavailable: {missing}")
    print(f"Saved 04A results to {args.output}")


if __name__ == "__main__":
    main()
