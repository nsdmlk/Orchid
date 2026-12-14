"""Create deterministic Orchid claim tables from the full pinned checkout, without fitting."""

import argparse
import csv
from functools import partial
import json
from pathlib import Path
import re
import subprocess
import sys
from zipfile import BadZipFile

from scripts import check_orchid_distribution, check_orchid_evidence as evidence, check_orchid_paired_rewards


SOURCE_PATHS = {
    "04A_v1": ("NOTE.md", "switches.csv"),
    "04B_v1": ("NOTE.md", "PROTOCOL.md", "protocol.json", "protocol.sha256", "analysis_provenance.json",
               "analysis/ordinary_k16_primary_blocks.csv", "analysis/crossing_groups.csv"),
    "04B2_v1": ("README.md", "audit.json", "inputs_sha256.csv", "pairing_decisions.csv",
                "controlled_cutoff_response_blocks.csv"),
    "04C_v1": ("README.md", "PROTOCOL.md", "AMENDMENTS.json", "protocol.json", "protocol.sha256",
               "analysis/primary_blocks.csv", "analysis/endpoints.csv", "analysis/per_head_start.csv",
               "analysis/metrics_verification.json", "analysis/budget_contrast_blocks.csv"),
    "04D_v1": ("NOTE.md", "code_provenance.json", "c_primary_blocks.csv", "B_rounding_amendment.json",
               "c_continuation_summary.csv", "c_joint_evidence.csv"),
    "04D2_v1": ("NOTE.md", "verification.json", "code_provenance.json", "primary_pairs.csv"),
    "04D3_v1": ("NOTE.md", "AMENDMENTS.json", "PRE_TRAINING_REVISION.json", "protocol.json",
                "analysis/verification.json", "analysis/predictions.npz", "analysis/run_index.csv",
                "analysis/primary_pairs.csv", "analysis/reuse_manifest.json"),
    "04D4_v1": ("PROTOCOL.md", "PROOF.md", "AMENDMENTS.json", "analysis/NOTE.md"),
    "04E_v1": ("NOTE.md", "DERIVATION.md", "SIMULATION.md", "HANDOFF.md", "population.csv",
               "reference_blocks.csv", "reference_summary.json", "decision_resolution.csv", "random_designs.csv"),
}


def sources(repo):
    relative = [evidence.BASE / stage / path for stage, paths in SOURCE_PATHS.items() for path in paths]
    relative += [evidence.ONLINE / name for name in ("PROTOCOL.md", "protocol.json", "analysis/checkpoints.csv",
                                                     "confirmation80/manifest.json", "confirmation20/manifest.json")]
    relative += [Path(name) for name in ("RESEARCH_LOG.md", "RESEARCH_AUDIT.md", "docs/github_actions.md",
                                         ".github/workflows/tests.yml")]
    revisions = {
        "04B producer": "9e3e1a78384f08b372331e6ba40b8e29d7b14e7a",
        "04D3 local freeze": "112d7da212981de8e63cdee0bb9c5e213ef0ceb5",
        "04D4 freeze": "86a800de84a9f881e748fb22b66ae0ff6af9cfe1",
        "04D4 results": "bc10f81215905e83e41d01101256c5de3a7b97ec",
    }
    for revision in revisions.values():
        subprocess.run(["git", "merge-base", "--is-ancestor", revision, evidence.BASELINE], cwd=repo, check=True)
    pinned_paths = {evidence.BASELINE: relative}
    for label, revision in revisions.items():
        stage = label.split()[0] + "_v1"
        pinned_paths[revision] = [evidence.BASE / stage / "protocol.json"]
    checked = {revision: {path.as_posix(): evidence.pinned_digest(repo, path, revision)
                          for path in paths}
               for revision, paths in pinned_paths.items()}
    return dict(pinned_revisions=revisions, files=checked)


def validate_claim_paths(repo):
    table = repo / evidence.BASE / "claim_review_v1/claims.csv"
    rows = evidence.indexed(evidence.read_csv(table), "claim_id")
    for (claim_id,), row in rows.items():
        evidence.require(re.fullmatch(r"[A-Z][A-Z0-9]*(?:-[A-Z]+)?", claim_id)
                         and all(row.values()), f"incomplete claim {claim_id}")
        for raw in row["paths"].split(" | "):
            path = Path(raw)
            evidence.require(not path.is_absolute() and ".." not in path.parts
                             and (repo / path).is_file(), f"{claim_id}: missing source {raw}")
            subprocess.run(["git", "cat-file", "-e", f"{evidence.BASELINE}:{raw}"], cwd=repo, check=True)
    return len(rows)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True, help="new directory for numeric outputs")
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    base = repo / evidence.BASE
    checks = {
        "sources": partial(sources, repo),
        "analytic": evidence.audit_a,
        "fitted_boundaries": partial(evidence.audit_b, base),
        "original_replay": partial(evidence.audit_c, base),
        "exploratory_readout": partial(evidence.audit_d2, base),
        "fresh_readout": partial(evidence.audit_d3, base),
        "paired_rewards": partial(check_orchid_paired_rewards.audit, repo),
        "distribution": partial(check_orchid_distribution.audit, repo),
        "online": partial(evidence.audit_online, repo),
        "claim_paths": partial(validate_claim_paths, repo),
    }
    failures = {}
    for name, check in checks.items():
        try:
            write_json(output / f"{name}.json", check())
        except (ValueError, KeyError, TypeError, IndexError, ArithmeticError, AssertionError, OSError, EOFError, BadZipFile,
                csv.Error, subprocess.CalledProcessError) as error:
            # Exact diagnostics can include file paths or raw arrays. Leave those in
            # the private terminal, with a compact durable record in the output.
            detail = " ".join(str(error).replace(str(repo) + "/", "").split())[:180]
            failures[name] = f"{type(error).__name__}: {detail}"
            print(f"{name}: {failures[name]}", file=sys.stderr)
    write_json(output / "validation.json", {"baseline": evidence.BASELINE, "failures": failures,
                                            "passed": sorted(checks.keys() - failures.keys())})
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
