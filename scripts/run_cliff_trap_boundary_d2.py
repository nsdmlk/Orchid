"""Compare paired online and target readouts from the saved constant-loss fits."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

from scripts.run_cliff_trap_boundary_d import ROOT, check_locations, git, sha256, write_json
from src.cliff_trap_boundary_d_figures import write_rows


ORIGINAL = "f54d948b09fc8cad9cf0cadbe6f1f6bcd87c1f5c"
BOUNDARY = Path("results/cliff_trap_boundary")
DEFAULTS = {name: BOUNDARY / f"{name.upper()}_v1" for name in ("04b", "04c", "04d")}
OUTPUT = BOUNDARY / "04D2_v1"
MODULE = "scripts.run_cliff_trap_boundary_d2"
UPSTREAM_SOURCES = (
    "src/agents/bootstrapped_dqn.py",
    "src/cliff_trap_boundary_b_train.py",
    "scripts/run_cliff_trap_boundary_c.py",
    "src/cliff_trap_boundary_b2_archive.py",
    "src/cliff_trap_boundary_c_inputs.py",
    "src/cliff_trap_boundary_c_metrics.py",
    "src/cliff_trap_boundary_c_report.py",
    "src/cliff_trap_boundary_c_stats.py",
    "src/cliff_trap_boundary_d_c.py",
    "src/cliff_trap_boundary_d_figures.py",
    "src/cliff_trap_boundary_numeric.py",
    "src/envs/tabular_mdps.py",
)
SOURCE_FILES = (
    "scripts/run_cliff_trap_boundary_d2.py",
    "scripts/package_cliff_trap_boundary_d2.py",
    "src/cliff_trap_boundary_d2_readouts.py",
    "src/cliff_trap_boundary_d2_pairs.py",
    "src/cliff_trap_boundary_d2_controls.py",
    "src/cliff_trap_boundary_d2_report.py",
    "docs/cliff_trap_boundary_d2.md",
)


def git_blob(revision: str, name: str) -> bytes:
    return subprocess.check_output(["git", "show", f"{revision}:{name}"], cwd=ROOT)


def original_hashes(roots: dict[str, Path]) -> tuple[list[dict], dict]:
    """Match the 04D publication and upstream definitions to its actual Git blobs."""
    identity = []
    names = git("ls-tree", "-r", "--name-only", ORIGINAL, "--", str(DEFAULTS["04d"])).splitlines()
    if not names:
        raise ValueError("04D has no published files at the pinned revision")
    for name in names:
        relative = Path(name).relative_to(DEFAULTS["04d"])
        actual = sha256(roots["04d"] / relative)
        expected = hashlib.sha256(git_blob(ORIGINAL, name)).hexdigest()
        if actual != expected:
            raise ValueError(f"04D pinned Git blob differs: {relative}")
        identity.append({"role": "04d", "path": relative.as_posix(), "sha256": actual, "matches_f54d948": True})

    for role, members in {
        "04b": ("protocol.json", "protocol.sha256", "resolved_config.json", "run_index.csv",
                "analysis_provenance.json", "analysis/endpoint_predictions.npz", "forecasts.npz",
                "analysis/ordinary_k16_primary_runs.csv", "analysis/endpoints.csv"),
        "04c": ("protocol.json", "protocol.sha256", "resolved_config.json", "run_index.csv", "AMENDMENTS.json",
                "analysis/endpoints.csv", "analysis/per_head_start.csv", "forecasts.npz",
                "seed_index.csv", "completion.json", "verification.json"),
    }.items():
        for relative in members:
            actual = sha256(roots[role] / relative)
            expected = hashlib.sha256(git_blob(ORIGINAL, (DEFAULTS[role] / relative).as_posix())).hexdigest()
            if actual != expected:
                raise ValueError(f"{role} pinned Git blob differs: {relative}")
            identity.append({"role": role, "path": relative, "sha256": actual, "matches_f54d948": True})

    for source in UPSTREAM_SOURCES:
        actual = sha256(ROOT / source)
        expected = hashlib.sha256(git_blob(ORIGINAL, source)).hexdigest()
        if actual != expected:
            raise ValueError(f"loaded archival source differs from {ORIGINAL[:7]}: {source}")
        identity.append({"role": "upstream_source", "path": source, "sha256": actual, "matches_f54d948": True})

    prior = json.loads((roots["04d"] / "verification.json").read_text(encoding="utf-8"))
    by_path = {row["path"]: row["sha256"] for row in identity if row["role"] == "04d"}
    if any(by_path.get(name) != digest for name, digest in prior["source_table_sha256"].items()):
        raise ValueError("04D figure/source table inventory differs from its verification record")
    results = prior["input_audits"]["04C"]["primary"]
    return identity, {"git_commit": ORIGINAL, "files_at_revision": len(names),
                      "verified_source_tables": len(prior["source_table_sha256"]),
                      "frozen_online_loss_variant_contrast": results}


def source_identity() -> dict:
    test_files = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "tests").glob("test_cliff_trap_boundary_d2*.py"))
    files = (*SOURCE_FILES, *test_files)
    found = {}
    head = git("rev-parse", "HEAD")
    for name in files:
        blob = subprocess.run(["git", "show", f"{head}:{name}"], cwd=ROOT, capture_output=True, check=False)
        committed = hashlib.sha256(blob.stdout).hexdigest() if blob.returncode == 0 else None
        actual = sha256(ROOT / name)
        found[name] = {"sha256": actual, "sha256_at_head": committed, "differs": actual != committed}
    pending = "".join(f"{record['sha256']}  {name}\n" for name, record in found.items() if record["differs"])
    return {"head": head, "branch": git("branch", "--show-current"), "files": found,
            "status_for_stage_sources": git("status", "--porcelain", "--untracked-files=all", "--", *files),
            "uncommitted_content_inventory_sha256": hashlib.sha256(pending.encode()).hexdigest() if pending else None}


def _cpu_model() -> str:
    info = Path("/proc/cpuinfo")
    if info.is_file():
        for line in info.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name":
                return value.strip()
    return platform.processor() or platform.machine()


def _tool_version(*cmd: str) -> str | None:
    try:
        completed = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return None
    lines = (completed.stdout or completed.stderr).splitlines()
    return lines[0] if completed.returncode == 0 and lines else None


def settings(roots: dict[str, Path]) -> dict:
    import torch

    training = json.loads((roots["04c"] / "resolved_config.json").read_text(encoding="utf-8"))
    parameters = training["agent"]
    for key, expected in {"target_tau": .05, "prior_scale": 1., "n_heads": 10, "td_weight_beta": 0.,
                          "batch_size": 64, "grad_clip": 10.}.items():
        if parameters[key] != expected:
            raise ValueError(f"04C archived parameter {key} differs from the documented update")
    return {
        "schema_version": 1,
        "exploratory": True,
        "training_updates": 0,
        "external_cross_check": "The optional prompt-bundle reference folder was unavailable. "
                                "Results were checked from the archived arrays, hashes and independent scoring.",
        "source_commit_for_original_04d": ORIGINAL,
        "command": f"python -m {MODULE} --output {OUTPUT.as_posix()}",
        "input_root_arguments": {name: str(path) for name, path in DEFAULTS.items()},
        "root_selection": {name: {"override": path.resolve() != (ROOT / DEFAULTS[name]).resolve()}
                           for name, path in roots.items()},
        "environment": {
            "python": platform.python_version(), "system": platform.system(), "machine": platform.machine(),
            "cpu_model": _cpu_model(), "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "math_thread_environment": {name: os.environ.get(name)
                                        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
            "packages": {name: version(name) for name in ("numpy", "torch", "matplotlib", "pandas", "PyYAML")},
            "tool_versions": {name: _tool_version(*command) for name, command in {
                "git": ("git", "--version"), "gh": ("gh", "--version"),
                "ruff": ("ruff", "--version"), "pdftoppm": ("pdftoppm", "-v"),
            }.items()},
        },
        "archived_agent": parameters,
        "linked_networks": {
            "deployed_policy": "Online network; greedy evaluation on the mean head Q. Target scoring is hypothetical.",
            "double_dqn": "Online head argmax selects next action. The corresponding target head supplies its value.",
            "target_parameter_update": "After each Adam step, target trainable parameters are 0.95 old target plus 0.05 updated online.",
            "target_q": "ReLU network parameter averaging need not equal averaging earlier Q outputs.",
            "prior": "Frozen, copied at initialization, excluded from Adam and target parameter updates.",
            "checkpoint_timing": "Both readouts saved after the optimizer and target parameter updates for the named step.",
            "tensors": "Float32 (checkpoints, 10 heads, 5 states including terminal, 2 actions). Score the four active states.",
            "trained_loss": "Huber residual clipping and the later global trainable gradient norm clip are separate.",
            "decision_precision": "Average heads in archived float32 then argmax; first action (safe) wins exact ties. "
                                  "Use float64 old tolerance only for masked ideals. Vote support may be 5 of 10.",
        },
        "primary": {"architecture": "dqn", "loss": "huber1", "p": .020, "N": 3200, "updates": 3000,
                    "independent_unit": "base_block", "blocks": 20,
                    "contrast": "target minus online", "seed": 541948,
                    "bootstrap_draws": 20000, "interval": "two-sided percentile, complete sorted blocks"},
    }


def compare_tables(prior: Path, hashes: dict[str, str]) -> dict:
    prior_names = {path.name for path in prior.glob("*.csv")}
    current_names = set(hashes)
    changed = [name for name in sorted(prior_names & current_names)
               if sha256(prior / name) != hashes[name]]
    missing = sorted(current_names - prior_names)
    extra = sorted(prior_names - current_names)
    return {"identical": not (changed or missing or extra), "compared": len(prior_names & current_names),
            "missing": missing, "extra": extra, "changed": changed}


def run(roots: dict[str, Path], output: Path, compare: Path | None = None) -> dict:
    from src.cliff_trap_boundary_d2_controls import run_controls
    from src.cliff_trap_boundary_d2_pairs import paired_aggregation
    from src.cliff_trap_boundary_d2_readouts import load_readouts
    from src.cliff_trap_boundary_d2_report import report

    check_locations(roots, output)
    output.mkdir(parents=True)
    try:
        fingerprints, original = original_hashes(roots)
        write_rows(output / "input_identity.csv", fingerprints)
        write_json(output / "settings.json", settings(roots))
        write_json(output / "code_provenance.json", source_identity())
        endpoints, heads, integrity = load_readouts(roots["04c"], output)
        pairs = paired_aggregation(endpoints, heads, output)
        controls = run_controls(roots["04b"], roots["04c"], output)
        summary = {"original_04d": original, "04c_archive": integrity, "paired_analysis": pairs,
                   "controls": controls}
        report(output, summary)
        numeric = {}
        for path in sorted(output.glob("*.csv")):
            contents = path.read_bytes()
            if b"\r\n" in contents:
                path.write_bytes(contents.replace(b"\r\n", b"\n"))
            numeric[path.name] = sha256(path)
        complete = {"training_updates": 0, "numeric_table_sha256": numeric, **summary}
        if compare is not None:
            complete["regeneration"] = compare_tables(compare, numeric)
        write_json(output / "verification.json", complete)
        if compare is not None and not complete["regeneration"]["identical"]:
            raise ValueError("regenerated CSVs differ; see verification.json")
    except (OSError, ValueError, KeyError, AssertionError, RuntimeError) as error:
        detail = str(error)
        for name, directory in roots.items():
            detail = detail.replace(str(directory.resolve()), f"[{name}]")
        detail = detail.replace(str(ROOT), "[Orchid]").replace(str(output.resolve()), "[output]")
        write_json(output / "failure.json", {"error": type(error).__name__, "detail": detail})
        raise
    return {"output": output.name, "csv_tables": len(numeric), "regeneration": complete.get("regeneration")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name, path in DEFAULTS.items():
        parser.add_argument(f"--{name}", type=Path, default=path, help=f"archive root (default {path})")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="fresh output directory")
    parser.add_argument("--compare-tables", type=Path, metavar="PRIOR_OUTPUT",
                        help="require byte-identical CSVs to a prior 04D2 run")
    args = parser.parse_args()
    print(json.dumps(run({name: getattr(args, name) for name in DEFAULTS}, args.output, args.compare_tables),
                     indent=2))


if __name__ == "__main__":
    main()
