"""Build and reopen a compact, explicitly listed Orchid 04C review ZIP."""

from __future__ import annotations

import argparse
import csv
import hashlib
from io import StringIO
import json
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from scripts.run_cliff_trap_boundary_c import OUTPUT, ROOT, TRAINING_FILES
from src.cliff_trap_boundary_c_report import ANALYSIS_SOURCES


NAME = "Orchid_04C_review.zip"
INVENTORY = "SHA256SUMS"
REQUIRED_RESULTS = (
    "README.md", "PROTOCOL.md", "protocol.json", "protocol.sha256", "resolved_config.json",
    "seed_index.csv", "run_index.csv", "completion.json", "verification.json",
    "AMENDMENTS.json", "TESTS.json", "theory.json", "theory_probabilities.csv",
    "theory_switches.csv", "theory_population_gaps.csv",
    "analysis/metrics_verification.json", "analysis/fitted_cells.csv", "analysis/endpoints.csv",
    "analysis/ideal_cells.csv", "analysis/ideal_endpoints.csv", "analysis/per_head_start.csv",
    "analysis/evidence_endpoints.csv", "analysis/evidence_summary.csv", "analysis/primary_blocks.csv",
    "analysis/primary_summary.csv", "analysis/budget_cells.csv", "analysis/budget_contrast_blocks.csv",
    "analysis/budget_contrasts.csv", "analysis/hazard_pairs.csv", "analysis/hazard_sensitivity.csv",
    "analysis/contrasts.json",
)
EXPECTED_TABLE_ROWS = {
    "seed_index.csv": 90, "run_index.csv": 540, "analysis/endpoints.csv": 1980,
    "analysis/per_head_start.csv": 19800, "analysis/primary_blocks.csv": 20,
    "analysis/primary_summary.csv": 1,
}
HISTORICAL = (
    "README.md", "pairing_blocks.csv", "controlled_cutoff_response_blocks.csv",
    "controlled_cutoff_response_summary.csv", "controlled_minus_ordinary_blocks.csv",
    "historical_tail_tolerance.csv",
)
REVIEW_SOURCES = tuple(dict.fromkeys((
    *TRAINING_FILES, *ANALYSIS_SOURCES, "scripts/package_cliff_trap_boundary_c.py",
    "src/cliff_trap_boundary_b_inputs.py", "scripts/analyze_cliff_trap_confirmation.py",
    "tests/test_cliff_trap_boundary_c_inputs.py", "tests/test_cliff_trap_boundary_c_metrics.py",
    "tests/test_cliff_trap_boundary_c_stats.py", "tests/test_cliff_trap_boundary_c_theory.py",
    "tests/test_cliff_trap_boundary_c_package.py",
)))


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _portable(name: str) -> None:
    path = PurePosixPath(name)
    if not name or path.is_absolute() or "\\" in name or ":" in name or "\x00" in name or (
        str(path) != name or name in (".", "..") or ".." in path.parts
    ):
        raise ValueError(f"nonportable member path {name!r}")


def _entry(archive: ZipFile, name: str, data: bytes) -> None:
    _portable(name)
    entry = ZipInfo(name)
    entry.compress_type = ZIP_DEFLATED
    entry.external_attr = 0o100644 << 16
    archive.writestr(entry, data, compresslevel=6)


def verify_zip(path: Path, expected: set[str]) -> dict:
    with ZipFile(path) as archive:
        names = archive.namelist()
        for name in names:
            _portable(name)
        if len(set(names)) != len(names) or set(names) != expected | {INVENTORY}:
            raise ValueError("unexpected, missing or duplicate ZIP entries")
        if (bad := archive.testzip()) is not None:
            raise ValueError(f"CRC check failed: {bad}")
        inventory = {}
        for line in archive.read(INVENTORY).decode("ascii").splitlines():
            digest, name = line.split("  ", 1)
            if name in inventory:
                raise ValueError(f"duplicate inventory path: {name}")
            inventory[name] = digest
        if inventory.keys() != expected:
            raise ValueError("inventory does not match the required member list")
        for name in expected:
            if _sha(archive.read(name)) != inventory[name]:
                raise ValueError(f"member SHA-256 mismatch: {name}")
    return {"zip": str(path.resolve()), "bytes": path.stat().st_size, "sha256": _sha(path.read_bytes()),
            "member_count": len(names), "verified_inventory_entries": len(inventory), "crc_pass": True}


def package(results: Path, review: Path, prior: Path) -> dict:
    results, review, prior = results.resolve(), review.resolve(), prior.resolve()
    if review.parent != results.parent or review.exists():
        raise ValueError("choose a fresh review directory alongside the results")
    missing = [name for name in HISTORICAL if not (prior / name).is_file()]
    sources = {f"code/{name}": (ROOT / name).read_bytes() for name in REVIEW_SOURCES}
    members = {name: (results / name).read_bytes() for name in REQUIRED_RESULTS}
    members.update({f"prior_04B2/{name}": (prior / name).read_bytes()
                    for name in HISTORICAL if name not in missing})
    protocol = json.loads(members["protocol.json"])
    if _sha(members["protocol.json"]) != members["protocol.sha256"].decode().split()[0]:
        raise ValueError("review protocol digest differs")
    analysis = json.loads(members["AMENDMENTS.json"])
    for name, digest in {**protocol["source_sha256"], **analysis["analysis_source_sha256"]}.items():
        if _sha(sources[f"code/{name}"]) != digest:
            raise ValueError(f"review code {name} does not match experiment provenance")
    for name in HISTORICAL:
        member = f"prior_04B2/{name}"
        frozen = protocol["development_sha256"].get(f"results/cliff_trap_boundary/04B2_v1/{name}")
        if member in members and frozen is not None and _sha(members[member]) != frozen:
            raise ValueError(f"review historical input {name} does not match experiment provenance")
    for name, rows in EXPECTED_TABLE_ROWS.items():
        actual = sum(1 for _ in csv.DictReader(StringIO(members[name].decode("utf-8"))))
        if actual != rows:
            raise ValueError(f"review table {name} has {actual} rows rather than {rows}")
    members.update(sources)
    members["REVIEW.json"] = (json.dumps({
        "study": "Orchid 04C", "historical_04B2_label": "exploratory",
        "missing_historical_files": missing,
        "portable_paths": True, "member_source_sha256": {name: _sha(data) for name, data in sources.items()},
        "packaging_command": "python -m scripts.package_cliff_trap_boundary_c "
                             "--results results/cliff_trap_boundary/04C_v1 "
                             "--review results/cliff_trap_boundary/04C_review_v1",
        "reproduction": "Apply the archived code snapshots to the matching Orchid checkout. "
                        "The checkout supplies earlier archival inputs. See README.md for training commands. "
                        "Use the package command with --verify-suite to create test evidence for a fresh run.",
    }, indent=2) + "\n").encode("utf-8")
    inventory = "".join(f"{_sha(members[name])}  {name}\n" for name in sorted(members)).encode("ascii")
    review.mkdir()
    temporary = review / "review.tmp"
    try:
        with ZipFile(temporary, mode="x") as archive:
            for name, data in sorted(members.items()):
                _entry(archive, name, data)
            _entry(archive, INVENTORY, inventory)
        verify_zip(temporary, set(members))
        path = review / NAME
        temporary.rename(path)
    finally:
        temporary.unlink(missing_ok=True)
    verification = {**verify_zip(path, set(members)), "missing_historical_files": missing}
    (review / "verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    return verification


def record_test_suite(results: Path) -> None:
    """Recreate test evidence for a fresh review after the analysis run."""
    target = results / "TESTS.json"
    if target.exists():
        raise FileExistsError(f"test verification already exists: {target}")
    if not (results / "verification.json").is_file():
        raise ValueError("run and analyze 04C before recording its review tests")
    arguments = ["-m", "unittest", "discover", "-s", "tests", "-v"]
    run = subprocess.run([sys.executable, *arguments], cwd=ROOT, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, check=False)
    report = run.stdout
    matched = re.search(rb"Ran (\d+) tests", report)
    if run.returncode or not matched or not report.strip().endswith(b"OK"):
        sys.stderr.write(report.decode("utf-8", errors="replace"))
        raise ValueError("repository unittest suite did not pass")
    target.write_text(json.dumps({
        "full_suite": {"command": "python " + " ".join(arguments), "passed": int(matched[1]),
                       "stdout_stderr_sha256": _sha(report)},
    }, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=OUTPUT)
    parser.add_argument("--review", type=Path, default=OUTPUT.with_name("04C_review_v1"))
    parser.add_argument("--prior", type=Path, default=OUTPUT.with_name("04B2_v1"))
    parser.add_argument("--verify-suite", action="store_true",
                        help="run the test suite to create TESTS.json for a fresh results directory")
    args = parser.parse_args()
    if args.verify_suite:
        record_test_suite(args.results)
    print(json.dumps(package(args.results, args.review, args.prior), indent=2))


if __name__ == "__main__":
    main()
