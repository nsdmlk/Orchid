"""Verified 04C analysis and compact research handoff."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from scripts.run_cliff_trap_boundary_b import file_sha256, write_json
from scripts.run_cliff_trap_boundary_c import ROOT, _validated_shard, load_protocol
from src.cliff_trap_boundary_c_metrics import analyze_metrics
from src.cliff_trap_boundary_c_stats import analyze_contrasts
from src.cliff_trap_boundary_c_theory import run_theory


ANALYSIS_SOURCES = (
    "src/cliff_trap_boundary_c_report.py", "src/cliff_trap_boundary_c_metrics.py",
    "src/cliff_trap_boundary_c_stats.py", "src/cliff_trap_boundary_online.py",
    "src/cliff_trap_boundary_b_analysis.py",
)
PRIOR_SUMMARY = ROOT / "results/cliff_trap_boundary/04B2_v1/controlled_cutoff_response_summary.csv"


def lock_analysis(root: Path) -> None:
    """Capture analysis code before loading fresh results."""
    _, digest = load_protocol(root)
    path = root / "AMENDMENTS.json"
    if path.exists():
        raise FileExistsError(f"analysis provenance already locked: {path}")
    write_json(path, {
        "date": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "protocol_sha256": digest,
        "changes_to_frozen_design_or_analyses": [],
        "note": "Locked implementation of the frozen analyses before opening any production predictions. "
                "Source fingerprints are separate because code was completed while fits ran.",
        "analysis_source_sha256": {p: file_sha256(ROOT / p) for p in ANALYSIS_SOURCES},
    })


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _verify_run(root: Path, protocol: dict, digest: str) -> dict:
    complete = _read_json(root / "completion.json")
    if complete["protocol_sha256"] != digest or complete["fits"] != 540 or complete["optimizer_steps"] != 3_240_000:
        raise ValueError("incomplete production fits")
    with (root / "run_index.csv").open(newline="", encoding="utf-8") as stream:
        entries = list(csv.DictReader(stream))
    index = {row["job_id"]: row for row in entries}
    expected = {job["job_id"] for job in protocol["jobs"]}
    if len(index) != len(entries) or set(index) != expected:
        raise ValueError("run index does not match the protocol")
    for suffix in (".npz", ".json"):
        if {p.stem for p in (root / "shards").glob(f"*{suffix}")} != expected:
            raise ValueError(f"unexpected or missing {suffix} shards")
    records = {record["dataset_id"]: record for record in protocol["datasets"]}
    grouped = {}
    for job in protocol["jobs"]:
        key = job["job_id"]
        dataset = records[job["dataset_id"]]
        marker = _validated_shard(root, job, dataset, digest)
        if marker is None:
            raise ValueError(f"missing completed fit {key}")
        reference = grouped.setdefault(dataset["model_seed"], marker["initial_sha256"])
        if reference != marker["initial_sha256"]:
            raise ValueError(f"initial Q or priors differ at {key}")
        for field, value in (
            ("result_sha256", marker["result_sha256"]), ("schedule_sha256", marker["schedule_sha256"]),
            ("dataset_sha256", dataset["dataset_sha256"]), ("dataset_id", dataset["dataset_id"]),
            ("base_block", dataset["base_block"]), ("pair_id", dataset["pair_id"]),
            ("p", dataset["p"]), ("N", dataset["N"]), ("architecture", job["architecture"]),
            ("variant", job["variant"]), ("optimizer_steps", marker["optimizer_steps"]),
            ("initial_q_sha256", reference["initial_q_samples"]), ("prior_q_sha256", reference["prior_q_samples"]),
        ):
            expected_value = "" if value is None else str(value)
            if index[key][field] != expected_value:
                raise ValueError(f"run index changed at {key} ({field})")
    return {"completion": complete, "validated_shards": len(index),
            "initialization_groups": len(grouped), "validated_protocol_sha256": digest}


def _prior_response() -> dict | None:
    if not PRIOR_SUMMARY.is_file():
        return None
    with PRIOR_SUMMARY.open(newline="", encoding="utf-8") as stream:
        row = next(r for r in csv.DictReader(stream) if r["architecture"] == "dqn")
    fields = ("mean_fitted_change", "mean_ideal_change", "mean_response_error", "mean_fitted_change_ci95_low",
              "mean_fitted_change_ci95_high", "mean_response_error_ci95_low", "mean_response_error_ci95_high")
    return {"exploratory": True, "blocks": int(row["blocks"]), "sha256": file_sha256(PRIOR_SUMMARY),
            **{p: float(row[p]) for p in fields}}


def _bounds(row: dict, start: str, digits: int = 3) -> str:
    lo, hi = (row[f"{start}_{end}"] for end in ("low", "high"))
    return f"[{lo:+.{digits}f}, {hi:+.{digits}f}]"


def _write_note(root: Path, protocol: dict, digest: str, metrics: dict, contrasts: dict, theory: dict, qa: dict) -> None:
    primary, growth = contrasts["primary"], contrasts["key_growth"]
    evidence = {(r["N"], r["updates"]): r for r in metrics["evidence_cells"] if r["architecture"] == "dqn"}
    budgets = {(r["view"], r["architecture"], r["variant"], r["p"], r["N"], r["updates"]):r
               for r in contrasts["budget_cells"]}
    hazards = {(r["architecture"], r["variant"], r["N"], r["updates"]):r for r in contrasts["hazard_sensitivity"]}
    n = primary["blocks"]
    main = evidence[3200, 3000]
    confirmed = main["datasets_joint_ideal_and_fitted_huber1_wrong_unanimous"]
    conditional_n = main["datasets_all_ten_joint_ideal"]
    verdict = ("Yes, in this study." if confirmed else "No such fitted DQN case appeared at the primary endpoint.")
    lines = [
        "# Orchid 04C | Research handoff for Erik and Ilya", "",
        f"**{verdict}** At .020, N=3200 and 3,000 updates, {conditional_n}/{n} datasets had ten supported "
        f"empirical MSE heads choosing safe and ten ideal Huber 1 heads choosing advance under the same masks. "
        f"Fitted Huber 1 was unanimously wrong in {confirmed}/{conditional_n} of those cases. "
        "Safe is optimal for expected discounted return in the .020 game.", "",
        f"Huber 1 and Huber 20 DQN had {primary['left_events']}/{n} and {primary['right_events']}/{n} wrong-unanimous starts. "
        f"The paired difference was {primary['difference']:+.1%}, 95% whole-block interval "
        f"{_bounds(primary, 'paired_bootstrap95')}. The exact marginal intervals were "
        f"{_bounds(primary, 'left_marginal_exact95')} and {_bounds(primary, 'right_marginal_exact95')}. "
        f"Paired counts (both, Huber 1 only, Huber 20 only, neither) were "
        f"{primary['both_event']}, {primary['left_only_event']}, {primary['right_only_event']}, {primary['neither_event']}.",
    ]
    if primary["paired_bootstrap_collapsed"]:
        lines.extend(["", f"The bootstrap point interval reflects the identical sampled block differences. "
                      f"The conservative exact 95% bound using opposite discordance endpoints was "
                      f"{_bounds(primary,'conservative95')}."])
    lines.extend([
        "", "## Data size and training budget", "",
        "| DQN cell at 3,000 updates | N=200 | N=800 | N=3200 |",
        "| --- | ---: | ---: | ---: |",
    ])
    for p in (.020, .005):
        for variant in ("huber1", "huber20", "mse"):
            row = [budgets["growth_all", "dqn", variant, p, size, 3000] for size in (200, 800, 3200)]
            cells = " | ".join(f"{r['wrong_unanimous_count']}/{r['blocks']}" for r in row)
            lines.append(f"| p={p:.3f}, {variant} wrong unanimous | {cells} |")
    lines.extend(["", f"The 200-to-3200 DQN Huber 1 change at .020 was {growth['difference']:+.1%}, "
                       f"95% {_bounds(growth, 'paired_bootstrap95')}.",
                  "", "| .020 DQN Huber 1, first ten blocks | N=200 | N=800 | N=3200 |",
                  "| --- | ---: | ---: | ---: |"])
    for label, view, updates in (
        ("Fixed N, 3,000", "fixed_N_long", (3000,)*3),
        ("Fixed N, 12,000", "fixed_N_long", (12000,)*3),
        ("Equal expected draws per row", "equal_expected_draws", (750, 3000, 12000)),
    ):
        row = [budgets[view, "dqn", "huber1", .020, size, step]
               for size, step in zip((200, 800, 3200), updates, strict=True)]
        lines.append(f"| {label} | " + " | ".join(f"{r['wrong_unanimous_count']}/{r['blocks']}" for r in row) + " |")
    lines.extend([
        "", "The equal-draw comparison uses about 87.27 expected draws per row. It links different budgets and "
        "sample sizes. The finite-table fits measure sampled optimization at those budgets. The exact empirical "
        "tables describe the loss-specific fixed point. The tested budgets do not identify the long-run fitted behavior.",
        "", "## Signed gap, action and return", "",
        "Hazard effects below compare the genuinely paired .020 and .005 datasets at N=3200 and 3,000 updates. "
        "Negative means the high-risk gap is lower. The whole grid, including 12,000-update pairs, is in the CSV.",
        "", "| Learner | Loss | Negative gap changes | Low advance/high safe | Mean fitted change | Mean empirical masked change |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for architecture in ("dqn", "table"):
        for variant in ("huber1", "huber20", "mse"):
            row = hazards[architecture, variant, 3200, 3000]
            lines.append(f"| {architecture} | {variant} | {row['fitted_negative']}/{row['paired_blocks']} | "
                         f"{row['advance_to_safe']}/{row['paired_blocks']} | {row['mean_fitted_gap_change']:+.6f} | "
                         f"{row['mean_masked_gap_change']:+.6f} |")
    lines.extend([
        "", "The population ideal changes are −0.003555 for Huber 1 and −0.152086 for Huber 20 and MSE. "
        "Keeping the signed gap distinct from mean-Q action, ten-head vote share and realized policy loss "
        "makes it possible to see correct ordering even when the action stays the same.",
        "", "## Evidence and ideal predictions", "",
        "| .020 at 3,000 | Both ideal decisions in all heads | Same event and Huber 1 wrong unanimity | Every head used an event |",
        "| --- | ---: | ---: | ---: |",
    ])
    for size in (200,800,3200):
        row = evidence[size,3000]
        lines.append(f"| N={size} | {row['datasets_all_ten_joint_ideal']}/{row['datasets']} | "
                     f"{row['datasets_joint_ideal_and_fitted_huber1_wrong_unanimous']}/{row['datasets']} | "
                     f"{row['datasets_all_heads_trained_catastrophe']}/{row['datasets']} |")
    lines.extend([
        "", "The independent binomial calculation gives joint ideal probabilities of 0.41901, 0.76870 and "
        "0.99744. At fixed empirical hazard frequency .020 the simulated mask-specific median switches were "
        "about 5.206, 5.857 and 6.206. The theory tables give the central 90% ranges and censoring counts. "
        "With finitely many heads, independent Bernoulli retention and support growing at every pair, retained "
        "rates concentrate at .020 away from both decision ties. This explains the ideal limit.",
        "", "## Verification and reproduction", "",
        f"Local revision `{protocol['git_head']}` with hashed working-tree sources. Protocol SHA-256 `{digest}`. "
        f"The run validated {qa['validated_shards']} fits and {metrics['verification']['fitted_endpoints']} fitted endpoints. "
        "Every distinct fitted or forecast policy encountered was checked against an independent active-state linear solve.",
        "",
    ])
    prior = qa["prior_exploratory_04B2"]
    if prior is not None:
        lines.extend([
            f"Prior 04B2 remains exploratory. Its 20 controlled DQN changes averaged "
            f"{prior['mean_fitted_change']:+.6f} with 95% block interval {_bounds(prior,'mean_fitted_change_ci95',6)}. "
            f"The mean deviation from the ideal was {prior['mean_response_error']:+.6f} with interval "
            f"{_bounds(prior,'mean_response_error_ci95',6)}.", "",
        ])
    else:
        lines.extend(["The prior 04B2 controlled summary was unavailable.", ""])
    lines.extend([
        "- [Frozen protocol](PROTOCOL.md) · [Seed index](seed_index.csv) · [Run index](run_index.csv) · "
        "[Analysis provenance](AMENDMENTS.json)",
        "- [Primary blocks](analysis/primary_blocks.csv) · [Budget contrasts](analysis/budget_contrasts.csv) · "
        "[Hazard pairs](analysis/hazard_pairs.csv) · [Fitted confidence and return](analysis/fitted_cells.csv)",
        "- [Evidence rows](analysis/evidence_endpoints.csv) · [Head start gaps](analysis/per_head_start.csv) · "
        "[Exact ideal probabilities](theory_probabilities.csv) · [Simulated switches](theory_switches.csv)",
        "", "Use a fresh output path from the matching checkout. Run on CPU with NumPy and PyTorch versions in the protocol.",
        "", "```sh",
        "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1",
        "python -m unittest discover -s tests -v",
        "python -m scripts.run_cliff_trap_boundary_c dry-run",
        "out=results/cliff_trap_boundary/04C_v2",
        'python -m scripts.run_cliff_trap_boundary_c freeze --output "$out"',
        'python -m src.cliff_trap_boundary_c_report --output "$out"',
        'python -m scripts.run_cliff_trap_boundary_c theory --output "$out"',
        'python -m scripts.run_cliff_trap_boundary_c train --output "$out" --workers 16',
        'python -m scripts.run_cliff_trap_boundary_c analyze --output "$out"',
        "```", "",
    ])
    (root / "README.md").write_text("\n".join(lines), encoding="utf-8")


def analyze(root: Path, protocol: dict, digest: str) -> dict:
    amendment = _read_json(root / "AMENDMENTS.json")
    if amendment["protocol_sha256"] != digest:
        raise ValueError("analysis provenance refers to a different design")
    for path, expected in amendment["analysis_source_sha256"].items():
        if file_sha256(ROOT / path) != expected:
            raise ValueError(f"analysis implementation changed after lock: {path}")
    qa = _verify_run(root, protocol, digest)
    fitted, metrics = analyze_metrics(root)
    contrasts = analyze_contrasts(fitted, protocol, root / "analysis")
    theory_path = root / "theory.json"
    theory = _read_json(theory_path) if theory_path.exists() else run_theory(root)
    if theory["seed"] != protocol["seed_streams"]["theory"]:
        raise ValueError("theory does not use the frozen stream")
    qa.update(metrics=metrics["verification"], prior_exploratory_04B2=_prior_response(),
              amendments=amendment["changes_to_frozen_design_or_analyses"])
    write_json(root / "verification.json", qa)
    _write_note(root, protocol, digest, metrics, contrasts, theory, qa)
    return {"metrics": metrics, "contrasts": contrasts, "theory": theory, "verification": qa}


def main() -> None:
    parser = argparse.ArgumentParser(description="Lock the 04C analysis implementation before reading production outputs.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lock_analysis(args.output)


if __name__ == "__main__":
    main()
