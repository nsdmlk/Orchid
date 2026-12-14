"""Build and verify the allowlisted Orchid 04D4 review archive."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path, PurePosixPath
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from scripts.run_cliff_trap_boundary_b import file_sha256, write_json
from scripts.run_cliff_trap_boundary_d4 import _freeze_commit
from src.cliff_trap_boundary_d4_analysis import OUTPUT_FILES
from src.cliff_trap_boundary_d4_inputs import METHOD_FILES, PAIR_MEMBERS, PIN, ROOT, checked_pair, load_protocol


NAME = "Orchid_04D4_review.zip"
INVENTORY = "SHA256SUMS"
FROZEN = (
    "PROTOCOL.md", "PROOF.md", "TESTS.json", "resolved_config.json", "archive_baselines.npz",
    "oracle_policies.csv", "population_ideal.csv", "masked_ideal_heads.csv", "masked_ideal_ensembles.csv",
    "masked_ideal_q.npz", "oracle_verification.json",
)
RECEIPTS = ("PRE_TRAINING_REVISION.json", "training_status.json", "AMENDMENTS.json", "REPRODUCTION.json")
REVIEW_METADATA = ("README.md", "GITHUB_STATUS.json", "REVIEW_STATUS.json")
ALLOWED_STATUS = {"completed", "partial_failure", "missing", "execution_failure"}
TEXT_SUFFIXES = {".md", ".json", ".csv", ".txt", ".sha256", ".py"}
PRIVATE_PATH = re.compile(rb"/(?:home|Users|run/media/[^/\s]+)(?:/[^/\s'\"<>]+)/")
CREDENTIAL = re.compile(
    rb"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    rb"-----BEGIN [A-Z ]+PRIVATE KEY-----|https?://[^/\s@]+:[^/\s@]+@"
)


def _portable(name: str) -> None:
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or name != path.as_posix()
            or any(not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", part) or part.endswith(".")
                   for part in path.parts)
            or path.suffix not in TEXT_SUFFIXES | {".npz"} and name != INVENTORY):
        raise ValueError(f"nonportable or disallowed member path {name!r}")


def _source(root: Path, name: str) -> bytes:
    _portable(name)
    current = root
    for part in PurePosixPath(name).parts:
        current /= part
        if current.is_symlink():
            raise ValueError(f"symlink in allowlisted input {name}")
    if not current.is_file():
        raise ValueError(f"missing allowlisted input {name}")
    return current.read_bytes()


def _digest(content: bytes) -> str:
    return sha256(content).hexdigest()


def _json(content: bytes) -> dict:
    result = json.loads(content)
    if not isinstance(result, dict):
        raise ValueError("expected a JSON object in the review archive")
    return result


def _text_checks(members: dict[str, bytes]) -> None:
    for name, data in members.items():
        if PurePosixPath(name).suffix in TEXT_SUFFIXES:
            data.decode("utf-8")
            if PRIVATE_PATH.search(data) or CREDENTIAL.search(data):
                raise ValueError(f"possible private path or credential in {name}")


def _markdown(status: dict) -> bytes:
    condition = (
        "**Partial review.** Missing or incomplete pairs are listed in the review status."
        if status["partial"] else "All 20 planned pairs have complete validated receipts."
    )
    return f"""# Orchid 04D4 review for Erik and Ilya

Read the [decision note](results/analysis/NOTE.md) and [paired table](results/analysis/paired_online.csv).
The constant −10 study remains primary. This secondary check compares the training updates and policies on the same ten low-hazard blocks after changing the terminal penalty.

{condition} [Review status](REVIEW_STATUS.json)

- Expected-return switch, ideal backups and finite-step argument. [Proof](results/PROOF.md) · [Protocol](results/PROTOCOL.md) · [Frozen settings and inputs](results/protocol.json)
- Exact trajectory, active catastrophes, archival parity and wide-cutoff control. [Pair status](results/analysis/pair_status.csv) · [Step summaries](results/analysis/step_comparisons.csv) · [First mismatches](results/analysis/first_mismatches.csv) · [Head exposure](results/analysis/head_exposure.csv) · [04D3 parity](results/analysis/archival_parity.csv) · [Control](results/analysis/control.csv)
- Fitted and revalued policies, true policy values and masked forecasts. [Case policies](results/analysis/case_policies.csv) · [Cross-scores](results/analysis/fixed_policy_cross_scores.csv) · [True oracle](results/oracle_policies.csv) · [Masked ideals](results/masked_ideal_ensembles.csv)
- Exact commands, environment, test results and revisions. [Reproduction](results/REPRODUCTION.json) · [Tests](results/TESTS.json) · [Freeze revision](results/PRE_TRAINING_REVISION.json) · [Amendments](results/AMENDMENTS.json) · [GitHub status](GITHUB_STATUS.json)

Use the matching Orchid checkout for historical inputs and apply the included source files under `code/` if needed. The compact pair arrays under `results/pairs/` retain comparisons for each recorded step, the event evidence and saved Q. The analysis command in the reproduction record uses these arrays without training. `SHA256SUMS` covers every other archive member.
""".encode("utf-8")


def _pair_sources(root: Path, protocol: dict, digest: str, commit: str) -> tuple[dict[str, bytes], dict]:
    members, statuses, hashed_receipts = {}, {}, {}
    blocks = {row["base_block"]: row for row in protocol["blocks"]}
    for plan in protocol["pairs"]:
        pair_id = plan["pair_id"]
        relative = f"pairs/{pair_id}"
        pair_root = root / relative
        if not pair_root.exists() and not pair_root.is_symlink():
            statuses[pair_id] = "missing"
            continue
        metadata = checked_pair(pair_root, protocol_sha256=digest, freeze_commit=commit,
                                input_check=blocks[plan["base_block"]]["checks"])
        if any(metadata.get(key) != value for key, value in plan.items()):
            raise ValueError(f"pair conditions disagree with the freeze for {pair_id}")
        if metadata["status"] not in {"completed", "partial_failure"}:
            raise ValueError(f"unexpected validated-pair status for {pair_id}")
        statuses[pair_id] = metadata["status"]
        for name in sorted(PAIR_MEMBERS):
            members[f"results/{relative}/{name}"] = _source(root, f"{relative}/{name}")
        receipt_file = members[f"results/{relative}/receipt.json"]
        receipt = _json(receipt_file)
        for name in ("metadata", "trace"):
            ext = "json" if name == "metadata" else "npz"
            if _digest(members[f"results/{relative}/{name}.{ext}"]) != receipt[f"{name}_sha256"]:
                raise ValueError(f"pair changed while packaging {pair_id}")
        hashed_receipts[pair_id] = _digest(receipt_file)
    return members, {"pair_status": statuses, "pair_receipts_sha256": hashed_receipts,
                     "validated_pair_receipts": len(hashed_receipts),
                     "completed_pairs": sum(status == "completed" for status in statuses.values()),
                     "partial": any(status != "completed" for status in statuses.values())}


def _fixed_members(root: Path, protocol: dict, github_status: Path) -> dict[str, bytes]:
    if set(protocol["files_sha256"]) != set(FROZEN):
        raise ValueError("frozen files differ from the review allowlist")
    members = {f"results/{name}": _source(root, name)
               for name in (*FROZEN, *RECEIPTS, "protocol.json", "protocol.sha256")}
    members.update({f"results/analysis/{name}": _source(root, f"analysis/{name}") for name in OUTPUT_FILES})
    members.update({f"code/{name}": _source(ROOT, name) for name in METHOD_FILES})
    members["GITHUB_STATUS.json"] = _source(github_status.parent, github_status.name)
    return members


def _validate_provenance(members: dict[str, bytes], protocol: dict, review: dict) -> None:
    digest = review["protocol_sha256"]
    commit = review["freeze_commit"]
    if (_digest(members["results/protocol.json"]) != digest
            or members["results/protocol.sha256"].decode().split() != [digest, "protocol.json"]):
        raise ValueError("packaged protocol does not match the freeze")
    for prefix, sources in (("results", protocol["files_sha256"]), ("code", protocol["source_sha256"])):
        for name, expected in sources.items():
            if _digest(members[f"{prefix}/{name}"]) != expected:
                raise ValueError(f"freeze evidence changed while packaging {name}")

    reproduction = _json(members["results/REPRODUCTION.json"])
    summary = _json(members["results/analysis/summary.json"])
    analysis_hashes = {name: _digest(members[f"results/analysis/{name}"]) for name in OUTPUT_FILES}
    if (reproduction["optimizer_steps"] != 0 or reproduction["members"] != analysis_hashes
            or summary["table_and_note_sha256"] != {name: h for name, h in analysis_hashes.items()
                                                    if name != "summary.json"}):
        raise ValueError("analysis differs from its independent reproduction receipt")
    if (summary["smoke"] or summary["inputs"]["pair_receipts_sha256"] != review["pair_receipts_sha256"]
            or summary["inputs"]["frozen_protocol_sha256"] != digest
            or summary["inputs"]["freeze_commit"] != commit):
        raise ValueError("analysis input receipts disagree with the packaged evidence")

    run = _json(members["results/training_status.json"])
    reported = {row["pair_id"]: row["status"] for row in run["pairs"]}
    study_status = review["pair_status"]
    if (len(reported) != len(run["pairs"]) or set(reported) - study_status.keys()
            or any(result not in ALLOWED_STATUS for result in reported.values())
            or any((reported.get(pair_id) not in {None, "missing", "execution_failure"}
                    if status == "missing" else reported.get(pair_id) != status)
                   for pair_id, status in study_status.items())):
        raise ValueError("training status disagrees with pair evidence")
    _json(members["GITHUB_STATUS.json"])
    _json(members["results/AMENDMENTS.json"])
    _json(members["results/TESTS.json"])


def _write_entry(archive: ZipFile, name: str, content: bytes) -> None:
    _portable(name)
    info = ZipInfo(name)
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    archive.writestr(info, content, compress_type=ZIP_DEFLATED, compresslevel=6)


def _read_table(archive: ZipFile, name: str, fields: tuple[str, ...]) -> list[dict]:
    reader = csv.DictReader(StringIO(archive.read(f"results/{name}").decode("utf-8")))
    if (reader.fieldnames is None or not set(fields).issubset(reader.fieldnames)
            or len(set(reader.fieldnames)) != len(reader.fieldnames)):
        raise ValueError(f"missing or duplicated fields in review table {name}")
    rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"uneven fields in review table {name}")
    return rows


def _verify_tables(archive: ZipFile, review: dict) -> None:
    statuses = review["pair_status"]
    valid = {pair_id for pair_id, status in statuses.items() if status != "missing"}
    required = (
        ("oracle_policies.csv", ("oracle_case", "policy"), 80),
        ("population_ideal.csv", ("cost", "cutoff"), 8),
        ("masked_ideal_heads.csv", ("base_block", "cost", "cutoff", "head"), 800),
        ("masked_ideal_ensembles.csv", ("base_block", "cost", "cutoff"), 80),
        ("analysis/case_policies.csv", ("pair_id", "cost", "readout"), 80),
        ("analysis/paired_online.csv", ("block", "cutoff"), 20),
        ("analysis/pair_status.csv", ("pair_id",), 20),
        ("analysis/head_exposure.csv", ("pair_id", "head"), len(valid) * 10),
        ("analysis/control.csv", ("pair_id",), len(valid)),
        ("analysis/archival_parity.csv", ("pair_id", "array", "window"),
         8 * sum(pair_id.endswith("-d01") for pair_id in valid)),
        ("analysis/fixed_policy_cross_scores.csv", ("pair_id", "source", "readout"),
         20 + 2 * review["completed_pairs"]),
    )
    for name, fields, count in required:
        rows = _read_table(archive, name, fields)
        keys = [tuple(row[field] for field in fields) for row in rows]
        if len(keys) != count or len(set(keys)) != count:
            raise ValueError(f"unexpected table size or duplicate rows in {name}")
    pair_rows = _read_table(archive, "analysis/pair_status.csv", ("pair_id", "status"))
    if {row["pair_id"]: row["status"] for row in pair_rows} != statuses:
        raise ValueError("paired status table disagrees with validated receipts")
    step_rows = _read_table(archive, "analysis/step_comparisons.csv", ("pair_id", "component"))
    if {row["pair_id"] for row in step_rows} != valid:
        raise ValueError("step summary omits validated pairs")
    first_rows = _read_table(archive, "analysis/first_mismatches.csv", ("pair_id", "component"))
    if set(Counter((row["pair_id"], row["component"]) for row in first_rows).values()) - {1}:
        raise ValueError("duplicate first mismatch in review table")


def verify_archive(path: Path, expected: set[str], review: dict) -> dict:
    with ZipFile(path) as archive:
        infos = archive.infolist()
        names = {info.filename for info in infos}
        for info in infos:
            _portable(info.orig_filename)
            if info.is_dir() or info.orig_filename != info.filename or info.flag_bits & 1:
                raise ValueError("unexpected ZIP entry type")
        if (len(infos) != len(names) or len({name.casefold() for name in names}) != len(names)
                or names != expected | {INVENTORY}):
            raise ValueError("unexpected, missing or duplicate ZIP entries")
        if (invalid := archive.testzip()) is not None:
            raise ValueError(f"CRC check failed for {invalid}")
        listed = {}
        for line in archive.read(INVENTORY).decode("ascii").splitlines():
            digest, name = line.split("  ", 1)
            _portable(name)
            if name in listed or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError(f"invalid or duplicate inventory entry {name}")
            listed[name] = digest
        if listed.keys() != expected:
            raise ValueError("SHA256SUMS differs from the exact member inventory")
        for name, digest in listed.items():
            if _digest(archive.read(name)) != digest:
                raise ValueError(f"ZIP member SHA-256 differs for {name}")
        if _json(archive.read("REVIEW_STATUS.json")) != review:
            raise ValueError("reopened review status differs")
        _verify_tables(archive, review)
    return {"member_count": len(names), "verified_member_hashes": len(listed),
            "crc_pass": True, "required_tables_pass": True}


def package(root: Path, github_status: Path, output: Path, *, allow_partial: bool = False) -> dict:
    root, output = root.resolve(), output.absolute()
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(root):
        raise ValueError("choose a fresh local review directory outside the study")
    protocol, digest = load_protocol(root)
    if protocol["smoke"]:
        raise ValueError("the disjoint development fixture is outside the production review")
    members = _fixed_members(root, protocol, github_status.absolute())
    provenance = _json(members["results/PRE_TRAINING_REVISION.json"])
    commit = provenance["freeze_commit"]
    if provenance["archive_commit"] != PIN or provenance["protocol_sha256"] != digest:
        raise ValueError("training provenance does not identify the packaged protocol and archive")
    _freeze_commit(root, protocol, commit, digest)
    pair_members, review = _pair_sources(root, protocol, digest, commit)
    if review["partial"] and not allow_partial:
        raise ValueError("incomplete study evidence requires --allow-partial")
    review.update(freeze_commit=commit, archive_commit=PIN, protocol_sha256=digest)
    members.update(pair_members)
    _validate_provenance(members, protocol, review)
    members["README.md"] = _markdown(review)
    members["REVIEW_STATUS.json"] = (json.dumps(review, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if not set(REVIEW_METADATA).issubset(members):
        raise ValueError("missing review metadata")
    _text_checks(members)
    contents = "".join(f"{_digest(data)}  {name}\n" for name, data in sorted(members.items())).encode("ascii")

    output.mkdir(parents=True, exist_ok=False)
    staging, final = output / "review.tmp", output / NAME
    try:
        with ZipFile(staging, "x") as archive:
            for name, data in sorted(members.items()):
                _write_entry(archive, name, data)
            _write_entry(archive, INVENTORY, contents)
        verified = verify_archive(staging, set(members), review)
        staging.rename(final)
    finally:
        staging.unlink(missing_ok=True)
    verified.update(zip=str(final.resolve()), bytes=final.stat().st_size, sha256=file_sha256(final),
                    partial=review["partial"], validated_pair_receipts=review["validated_pair_receipts"],
                    completed_pairs=review["completed_pairs"])
    write_json(output / "verification.json", verified)
    return verified


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--github-status", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    print(json.dumps(package(args.root, args.github_status, args.output, allow_partial=args.allow_partial), indent=2))


if __name__ == "__main__":
    main()
