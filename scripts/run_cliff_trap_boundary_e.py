"""Rebuild the 04E fixed-mean penalty study without fitting agents."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import tempfile

import numpy as np

from src.cliff_trap_boundary_e import population_rows, true_policy_values, validate_empirical
from src.cliff_trap_boundary_e_inputs import audit_inputs, audit_saturation
from src.cliff_trap_boundary_e_simulation import simulate


THREAD_SETTINGS = ("MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def json_value(value):
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(json_value(value), indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")


def write_records(path: Path, records: list[dict]) -> None:
    rows = json_value(records)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, separators=(",", ":"), sort_keys=True)
                             if isinstance(value, (list, dict)) else value for key, value in row.items()})


def environment_settings() -> dict:
    return {
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "packages": {name: importlib.metadata.version(name)
                     for name in ("numpy", "torch", "PyYAML", "matplotlib")},
        "threads": {name: os.environ.get(name) for name in THREAD_SETTINGS},
        "matplotlib_backend": "Agg",
        "pythondontwritebytecode": os.environ.get("PYTHONDONTWRITEBYTECODE"),
    }


def policy_rows() -> list[dict]:
    rows = []
    for probability in (0.01, 0.02):
        constant = true_policy_values(probability, "constant")
        pareto = true_policy_values(probability, "pareto")
        np.testing.assert_array_equal(constant, pareto)
        for index, (constant_values, pareto_values) in enumerate(zip(constant, pareto, strict=True)):
            rows.append({"probability": probability, "policy": f"{index:04b}", "constant_values": constant_values,
                         "pareto_values": pareto_values, "start_value": constant_values[0]})
    return rows


def figure(output: Path, reference_rows: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    rows = sorted((row for row in reference_rows if row["estimator"] == "masked"), key=lambda row: row["block"])
    fields = ("block", "constant_gap", "pareto_gap_mean", "pareto_gap_p05", "pareto_gap_p95", "upper_gap",
              "safe_to_advance_conditional_rate", "block_rate_limits", "analytically_impossible", "zero_upper_95")
    write_records(output / "decision_resolution.csv", [{key: row[key] for key in fields} for row in rows])

    def column(name):
        return np.array([row[name] for row in rows])

    x = column("block")
    teal, gold, gray = "#16776f", "#a54c17", "#45505c"
    fig, (gaps, rates) = plt.subplots(2, 1, sharex=True, figsize=(9.6, 6.5),
                                    gridspec_kw={"height_ratios": [1.25, 1]})
    fig.subplots_adjust(left=.12, right=.976, bottom=.16, top=.84, hspace=.28)
    fig.text(.12, .95, "Eight events per archived replay block", fontsize=20, weight="bold", color="#17252f")
    fig.text(.12, .902, "Huber 14 · 10 overlapping heads · 20,000 severity lists per block", fontsize=11, color=gray)

    gaps.axhline(0, color="#32343a", lw=1.15, linestyle="--", label="Zero boundary")
    gaps.vlines(x, column("pareto_gap_p05"), column("pareto_gap_p95"), color=teal, alpha=.55, lw=3)
    gaps.scatter(x, column("pareto_gap_mean"), color=teal, label="Pareto mean and 5–95% spread", zorder=4)
    gaps.scatter(x - .13, column("constant_gap"), color=gray, marker="s", s=32, label="Constant penalty", zorder=4)
    gaps.scatter(x + .13, column("upper_gap"), edgecolor=gold, facecolor="white", marker="^", s=43,
                 label="All severities at minimum", zorder=4)
    gaps.set_ylabel("Start gap G")
    gaps.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncols=4, fontsize=8, frameon=False)

    rate = 100 * column("safe_to_advance_conditional_rate")
    impossible = column("analytically_impossible")
    observed = rate > 0
    unresolved = ~observed & ~impossible
    lo, hi = 100 * column("block_rate_limits").T
    rates.vlines(x[observed], lo[observed], hi[observed], color=teal, lw=1.5, zorder=2)
    rates.scatter(x[observed], rate[observed], color=teal, label="Observed rate and 95% MC interval", zorder=3)
    rates.scatter(x[impossible], np.zeros(impossible.sum()), color=gray, marker="x", s=41,
                  label="Switch impossible", zorder=3)
    rates.scatter(x[unresolved], np.zeros(unresolved.sum()), edgecolor=gold, facecolor="white", marker="o", s=40,
                  label="Zero observed, switch possible", zorder=3)
    for block, value in zip(x[observed], rate[observed], strict=True):
        rates.annotate(f"{value:.3g}%", (block, value), xytext=(0, 7), textcoords="offset points", ha="center",
                       fontsize=8, color=teal)
    rates.set_yscale("symlog", linthresh=.25)
    rates.set_yticks([0, .1, 1, 10, 60], labels=["0", "0.1", "1", "10", "60"])
    rates.set_ylim(-.045, 110)
    rates.set_ylabel("Safe → advance (%)")
    rates.set_xlabel("04B constructed block")
    rates.set_xticks(x, labels=[f"b{block:02d}" for block in x])
    rates.legend(loc="upper center", bbox_to_anchor=(.5, -.34), ncols=3, fontsize=8, frameon=False)
    for axis in (gaps, rates):
        axis.set_xlim(-.55, 9.55)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#e5e9ec", lw=.75)
        axis.set_axisbelow(True)
    fig.savefig(output / "decision_resolution.png", dpi=175, metadata={"Title": "04E decision resolution"})
    plt.close(fig)


def build(output: Path, repo_root: Path) -> None:
    if output.exists():
        raise FileExistsError(f"a fresh output directory is required: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="orchid-04e-build-", dir=output.parent) as scratch:
        exports = Path(scratch) / "exports"
        exports.mkdir()
        blocks, audit = audit_inputs(repo_root)
        write_records(exports / "input_datasets.csv", audit.pop("datasets"))
        write_records(exports / "fitted_controls.csv", audit.pop("controls"))
        write_json(exports / "input_audit.json", audit)
        saturation = audit_saturation(repo_root)
        write_records(exports / "saturation_04d4.csv", saturation.pop("blocks"))
        write_json(exports / "saturation_04d4.json", saturation)
        write_records(exports / "population.csv", population_rows())
        write_records(exports / "true_policy_values.csv", policy_rows())
        write_json(exports / "solver_validation.json", validate_empirical())

        simulations = simulate(blocks)
        write_records(exports / "reference_blocks.csv", simulations["reference_blocks"])
        write_json(exports / "reference_summary.json", simulations["reference_summary"])
        write_records(exports / "archived_ideal_controls.csv", simulations["archived_controls"])
        write_records(exports / "archived_ideal_summary.csv", simulations["archived_control_summary"])
        write_records(exports / "random_designs.csv", simulations["random_designs"])
        write_records(exports / "random_blocks.csv", simulations["random_blocks"])
        write_json(exports / "settings.json", {
            "simulation": simulations["stream_settings"],
            "environment": environment_settings(),
            "hazard_rows": 800,
            "other_rows_per_pair": 200,
            "frozen_updates_verified": 3000,
            "heads": 10,
            "mask_probability": 0.5,
            "training_fits": 0,
            "analysis_arithmetic": "float64, with separate float32 reward and mean-Q checks",
            "archive_tie_tolerance": 1e-10,
        })
        figure(exports, simulations["reference_blocks"])
        write_json(exports / "export_sha256.json", {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(exports.iterdir())
        })
        exports.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Fresh output directory")
    parser.add_argument("--repo-root", type=Path, default=Path("."), help="Orchid repository with the frozen archives")
    args = parser.parse_args()
    build(args.output, args.repo_root.resolve())


if __name__ == "__main__":
    main()
