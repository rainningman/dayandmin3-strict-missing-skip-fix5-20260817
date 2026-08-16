from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

STOP_SCHEMA = "STOP_REPAIR_EVIDENCE_SCHEMA"
STOP_NOT_INDEPENDENT = "STOP_REPAIR_SOURCE_NOT_INDEPENDENT"
STOP_DAILY = "STOP_REPAIR_DAILY_SOURCE_FORBIDDEN"
STOP_HASH = "STOP_REPAIR_HASH_MISMATCH"
STOP_LINEAGE = "STOP_REPAIR_SOURCE_LINEAGE_MISMATCH"
STOP_INCOMPLETE = "STOP_REPAIR_MINUTE_INCOMPLETE"
STOP_DUPLICATE = "STOP_REPAIR_DUPLICATE_MINUTE"
STOP_NONFINITE = "STOP_REPAIR_NONFINITE"
STOP_DENOMINATOR = "STOP_REPAIR_DENOMINATOR_CHANGE"
STOP_TEST = "STOP_TEST_ACCESS_LOCK"

HEX = set("0123456789abcdef")
FIELDS = ["open", "high", "low", "close", "volume", "amount"]
DEVELOPMENT_HARD_END = "2022-12-30"
SOURCE_ROWS_DERIVATION = "FILTER_PARENT_CSV_INSTRUMENT_DATE_EXACT_CAUSAL_SESSION_V1"
INDEPENDENCE_EVIDENCE_KIND = "INDEPENDENT_REAL_1M_SOURCE_PROVENANCE"


def _stop(code: str, message: str) -> RuntimeError:
    return RuntimeError(f"{code}: {message}")


def _is_sha256(value: Any) -> bool:
    text = str(value).lower()
    return len(text) == 64 and all(ch in HEX for ch in text)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def tree_sha256(root: Path) -> str:
    if not root.is_dir():
        raise _stop(STOP_HASH, f"source tree does not exist: {root}")
    files = sorted(path for path in root.rglob("*") if path.is_file())
    if not files:
        raise _stop(STOP_HASH, f"source tree is empty: {root}")
    h = hashlib.sha256()
    for path in files:
        rel = path.relative_to(root).as_posix().encode("utf-8")
        digest = sha256_file(path).encode("ascii")
        h.update(len(rel).to_bytes(8, "big"))
        h.update(rel)
        h.update(path.stat().st_size.to_bytes(8, "big"))
        h.update(digest)
    return h.hexdigest()


def _required_file(path: Path | None, *, label: str, stop_code: str = STOP_HASH) -> Path:
    if path is None:
        raise _stop(stop_code, f"{label} must be explicitly provided")
    if not path.is_file():
        raise _stop(stop_code, f"{label} does not exist or is not a file: {path}")
    return path


def _required_tree(path: Path | None) -> Path:
    if path is None:
        raise _stop(STOP_HASH, "source_tree_root must be explicitly provided")
    if not path.is_dir():
        raise _stop(STOP_HASH, f"source tree does not exist: {path}")
    return path


def _tree_member(root: Path, relpath: Any, *, label: str, supplied_path: Path | None = None) -> Path:
    text = str(relpath or "").strip()
    if not text:
        raise _stop(STOP_LINEAGE, f"missing {label} tree relative path")
    root_resolved = root.resolve()
    candidate = (root / text).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise _stop(STOP_LINEAGE, f"{label} escapes source tree: {text}") from exc
    if not candidate.is_file():
        raise _stop(STOP_LINEAGE, f"{label} is missing from source tree: {text}")
    if supplied_path is not None and supplied_path.resolve() != candidate:
        raise _stop(STOP_LINEAGE, f"supplied {label} is not the bound source-tree member: {supplied_path}")
    return candidate


def expected_minutes(date_text: str) -> list[datetime]:
    day = datetime.strptime(date_text, "%Y-%m-%d")
    morning_start = day.replace(hour=9, minute=31)
    afternoon_start = day.replace(hour=13, minute=1)
    return [morning_start + timedelta(minutes=i) for i in range(120)] + [
        afternoon_start + timedelta(minutes=i) for i in range(105)
    ]


def _parse_datetime(value: str) -> datetime:
    text = str(value).strip().replace("T", " ")
    try:
        return datetime.fromisoformat(text)
    except ValueError as exc:
        raise _stop(STOP_SCHEMA, f"invalid datetime value={value!r}") from exc


def _canonical_numeric(value: Any, *, field: str) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise _stop(STOP_NONFINITE, f"non-numeric {field} value") from exc
    if not math.isfinite(numeric):
        raise _stop(STOP_NONFINITE, f"nonfinite {field} value")
    return numeric.hex()


def _read_csv_semantic_rows(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            columns = list(reader.fieldnames or [])
            required_columns = ["instrument", "datetime", *FIELDS]
            if columns != required_columns:
                raise _stop(STOP_SCHEMA, f"source rows columns must be exact {required_columns}, got={columns}")
            rows = list(reader)
    except RuntimeError:
        raise
    except Exception as exc:
        raise _stop(STOP_SCHEMA, f"cannot parse source CSV: {path}") from exc
    return columns, rows


def _canonical_row(row: dict[str, Any]) -> tuple[str, ...]:
    instrument = str(row.get("instrument", "")).strip().upper()
    if not instrument:
        raise _stop(STOP_SCHEMA, "empty instrument in source row")
    ts = _parse_datetime(row.get("datetime", ""))
    return (
        instrument,
        ts.strftime("%Y-%m-%d %H:%M"),
        *[_canonical_numeric(row.get(field), field=field) for field in FIELDS],
    )


def _read_source_rows(path: Path, *, instrument: str, date_text: str) -> dict[str, Any]:
    _, rows = _read_csv_semantic_rows(path)
    if not rows:
        raise _stop(STOP_INCOMPLETE, "source rows file is empty")

    timestamps: list[datetime] = []
    canonical_rows: list[tuple[str, ...]] = []
    nonfinite = 0
    for row in rows:
        if str(row["instrument"]).strip().upper() != instrument.upper():
            raise _stop(STOP_SCHEMA, "source rows file contains another instrument")
        ts = _parse_datetime(row["datetime"])
        if ts.strftime("%Y-%m-%d") != date_text:
            raise _stop(STOP_SCHEMA, "source rows file contains another trade date")
        timestamps.append(ts)
        try:
            canonical_rows.append(_canonical_row(row))
        except RuntimeError as exc:
            if str(exc).startswith(STOP_NONFINITE):
                nonfinite += 1
            else:
                raise

    expected = expected_minutes(date_text)
    expected_set = set(expected)
    timestamp_set = set(timestamps)
    duplicate_count = len(timestamps) - len(timestamp_set)
    missing_count = len(expected_set - timestamp_set)
    extra_count = len(timestamp_set - expected_set)
    observed_sorted = sorted(timestamp_set)
    observed_payload = [value.strftime("%Y-%m-%d %H:%M") for value in observed_sorted]

    return {
        "raw_row_count": len(rows),
        "raw_timestamp_min": min(timestamps).strftime("%Y-%m-%d %H:%M"),
        "raw_timestamp_max": max(timestamps).strftime("%Y-%m-%d %H:%M"),
        "selected_row_count": len(rows),
        "selected_timestamp_min": min(timestamps).strftime("%Y-%m-%d %H:%M"),
        "selected_timestamp_max": max(timestamps).strftime("%Y-%m-%d %H:%M"),
        "missing_minute_count": missing_count,
        "duplicate_minute_count": duplicate_count,
        "extra_minute_count": extra_count,
        "nonfinite_value_count": nonfinite,
        "observed_minutes_sha256": sha256_json(observed_payload),
        "canonical_rows": sorted(canonical_rows),
        "canonical_rows_sha256": sha256_json(sorted(canonical_rows)),
    }


def _derive_parent_selected_rows(path: Path, *, instrument: str, date_text: str) -> dict[str, Any]:
    _, rows = _read_csv_semantic_rows(path)
    selected: list[tuple[str, ...]] = []
    for row in rows:
        row_instrument = str(row.get("instrument", "")).strip().upper()
        ts = _parse_datetime(row.get("datetime", ""))
        if row_instrument == instrument.upper() and ts.strftime("%Y-%m-%d") == date_text:
            selected.append(_canonical_row(row))
    if not selected:
        raise _stop(STOP_LINEAGE, "parent source artifact has no rows for requested instrument/date")
    return {
        "parent_row_count": len(rows),
        "selected_row_count": len(selected),
        "canonical_rows": sorted(selected),
        "canonical_rows_sha256": sha256_json(sorted(selected)),
    }


def _validate_independence_evidence(
    path: Path,
    *,
    evidence: dict[str, Any],
) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise _stop(STOP_NOT_INDEPENDENT, f"independence evidence is not valid JSON: {path}") from exc
    required = {
        "schema_version",
        "evidence_kind",
        "primary_source_id",
        "repair_source_id",
        "source_independent",
        "source_frequency",
        "independence_basis",
        "provenance_record_id",
    }
    missing = sorted(required.difference(payload))
    if missing:
        raise _stop(STOP_NOT_INDEPENDENT, f"independence evidence missing fields={missing}")
    if int(payload.get("schema_version", -1)) != 1:
        raise _stop(STOP_NOT_INDEPENDENT, "independence evidence schema_version must be 1")
    if payload.get("evidence_kind") != INDEPENDENCE_EVIDENCE_KIND:
        raise _stop(STOP_NOT_INDEPENDENT, "unexpected independence evidence kind")
    if payload.get("source_independent") is not True:
        raise _stop(STOP_NOT_INDEPENDENT, "independence evidence does not assert an independent source")
    if str(payload.get("source_frequency", "")).lower() != "1min":
        raise _stop(STOP_NOT_INDEPENDENT, "independence evidence must refer to a real 1min source")
    if str(payload.get("primary_source_id")) != str(evidence.get("primary_source_id")):
        raise _stop(STOP_NOT_INDEPENDENT, "independence evidence primary_source_id mismatch")
    if str(payload.get("repair_source_id")) != str(evidence.get("repair_source_id")):
        raise _stop(STOP_NOT_INDEPENDENT, "independence evidence repair_source_id mismatch")
    if not str(payload.get("independence_basis", "")).strip() or not str(payload.get("provenance_record_id", "")).strip():
        raise _stop(STOP_NOT_INDEPENDENT, "independence evidence requires a non-empty basis and provenance record id")
    return payload


def validate_repair_evidence(
    evidence: dict[str, Any],
    *,
    source_tree_root: Path | None = None,
    source_rows_file: Path | None = None,
    independence_evidence_file: Path | None = None,
    builder_file: Path | None = None,
    config_file: Path | None = None,
    output_file: Path | None = None,
) -> dict[str, Any]:
    required = {
        "schema_version", "instrument", "date", "coverage_denominator",
        "primary_source_id", "repair_source_id", "source_independent",
        "independence_evidence_sha256", "independence_evidence_tree_relpath",
        "source_frequency", "source_tree_sha256", "source_rows_sha256", "source_rows_tree_relpath",
        "source_parent_tree_relpath", "source_parent_sha256", "source_rows_derivation",
        "raw_row_count", "raw_timestamp_min", "raw_timestamp_max",
        "selected_row_count", "selected_timestamp_min", "selected_timestamp_max",
        "fields", "missing_minute_count", "duplicate_minute_count", "nonfinite_value_count",
        "observed_minutes_sha256", "builder_sha256", "config_sha256", "output_sha256",
    }
    missing = sorted(required.difference(evidence))
    if missing:
        raise _stop(STOP_SCHEMA, f"missing fields={missing}")

    if int(evidence["coverage_denominator"]) != 300:
        raise _stop(STOP_DENOMINATOR, "repair evidence may not change CSI300 denominator")
    try:
        evidence_date = datetime.strptime(str(evidence["date"]), "%Y-%m-%d")
        hard_end = datetime.strptime(DEVELOPMENT_HARD_END, "%Y-%m-%d")
    except ValueError as exc:
        raise _stop(STOP_SCHEMA, f"invalid repair evidence date={evidence['date']!r}") from exc
    if evidence_date > hard_end:
        raise _stop(STOP_TEST, f"repair evidence date exceeds development hard end: {evidence['date']}")
    if str(evidence["source_frequency"]).lower() != "1min":
        raise _stop(STOP_DAILY, "only a real 1min repair source is admissible; daily->minute synthesis is forbidden")
    if not bool(evidence["source_independent"]) or str(evidence["repair_source_id"]) == str(evidence["primary_source_id"]):
        raise _stop(STOP_NOT_INDEPENDENT, "repair source must be independent from the primary 1m source")
    if str(evidence.get("source_rows_derivation")) != SOURCE_ROWS_DERIVATION:
        raise _stop(STOP_LINEAGE, f"source_rows_derivation must be {SOURCE_ROWS_DERIVATION}")

    for key in (
        "independence_evidence_sha256", "source_tree_sha256", "source_rows_sha256", "source_parent_sha256",
        "observed_minutes_sha256", "builder_sha256", "config_sha256", "output_sha256",
    ):
        if not _is_sha256(evidence[key]):
            raise _stop(STOP_HASH, f"invalid or missing {key}")

    source_root = _required_tree(source_tree_root)
    rows_supplied = _required_file(source_rows_file, label="source_rows_file")
    independence_supplied = _required_file(independence_evidence_file, label="independence_evidence_file")
    builder_path = _required_file(builder_file, label="builder_file")
    config_path = _required_file(config_file, label="config_file")
    output_path = _required_file(output_file, label="output_file")

    rows_path = _tree_member(
        source_root, evidence.get("source_rows_tree_relpath"), label="source_rows", supplied_path=rows_supplied
    )
    independence_path = _tree_member(
        source_root,
        evidence.get("independence_evidence_tree_relpath"),
        label="independence_evidence",
        supplied_path=independence_supplied,
    )
    parent_path = _tree_member(source_root, evidence.get("source_parent_tree_relpath"), label="source_parent")
    if parent_path.resolve() == rows_path.resolve():
        raise _stop(STOP_LINEAGE, "source parent artifact must be distinct from derived source_rows file")

    actual_hashes = {
        "source_tree_sha256": tree_sha256(source_root),
        "source_rows_sha256": sha256_file(rows_path),
        "source_parent_sha256": sha256_file(parent_path),
        "independence_evidence_sha256": sha256_file(independence_path),
        "builder_sha256": sha256_file(builder_path),
        "config_sha256": sha256_file(config_path),
        "output_sha256": sha256_file(output_path),
    }
    for key, actual in actual_hashes.items():
        expected = str(evidence[key]).lower()
        if actual != expected:
            raise _stop(STOP_HASH, f"{key} mismatch expected={expected} actual={actual}")

    _validate_independence_evidence(independence_path, evidence=evidence)

    if list(evidence["fields"]) != FIELDS:
        raise _stop(STOP_SCHEMA, f"fields must be exact OHLCVA order {FIELDS}")

    actual_rows = _read_source_rows(
        rows_path,
        instrument=str(evidence["instrument"]),
        date_text=str(evidence["date"]),
    )
    parent_selected = _derive_parent_selected_rows(
        parent_path,
        instrument=str(evidence["instrument"]),
        date_text=str(evidence["date"]),
    )
    if parent_selected["canonical_rows"] != actual_rows["canonical_rows"]:
        raise _stop(STOP_LINEAGE, "source_rows are not the deterministic instrument/date rowset derived from bound parent artifact")

    if actual_rows["duplicate_minute_count"] != 0:
        raise _stop(STOP_DUPLICATE, "duplicate 1m timestamps are forbidden")
    if actual_rows["nonfinite_value_count"] != 0:
        raise _stop(STOP_NONFINITE, "NaN/Inf OHLCVA values are forbidden")
    if actual_rows["missing_minute_count"] != 0 or actual_rows["extra_minute_count"] != 0:
        raise _stop(STOP_INCOMPLETE, "selected 1m rowset must be exactly the 225 causal session minutes")
    if actual_rows["selected_row_count"] != 225:
        raise _stop(STOP_INCOMPLETE, "selected causal session must contain exactly 225 real 1m rows")
    if actual_rows["selected_timestamp_min"][-5:] != "09:31":
        raise _stop(STOP_INCOMPLETE, "selected minute range must begin at 09:31")
    if actual_rows["selected_timestamp_max"][-5:] != "14:45":
        raise _stop(STOP_INCOMPLETE, "selected minute range must end at 14:45")

    for key in (
        "raw_row_count", "raw_timestamp_min", "raw_timestamp_max",
        "selected_row_count", "selected_timestamp_min", "selected_timestamp_max",
        "missing_minute_count", "duplicate_minute_count", "nonfinite_value_count",
    ):
        if actual_rows[key] != evidence[key]:
            raise _stop(STOP_SCHEMA, f"claimed {key} does not match actual rowset: expected={evidence[key]!r} actual={actual_rows[key]!r}")

    actual_minutes_hash = actual_rows["observed_minutes_sha256"]
    if actual_minutes_hash != str(evidence["observed_minutes_sha256"]).lower():
        raise _stop(STOP_HASH, "observed_minutes_sha256 mismatch against actual rowset")

    return {
        "status": "PASS_EVIDENCE_ONLY",
        "construction_authorized": False,
        "instrument": str(evidence["instrument"]),
        "date": str(evidence["date"]),
        "coverage_denominator": 300,
        **actual_hashes,
        "source_rows_derivation": SOURCE_ROWS_DERIVATION,
        "source_rows_semantic_sha256": actual_rows["canonical_rows_sha256"],
        "parent_selected_rows_semantic_sha256": parent_selected["canonical_rows_sha256"],
        "observed_minutes_sha256": actual_minutes_hash,
        "raw_row_count": actual_rows["raw_row_count"],
        "selected_row_count": actual_rows["selected_row_count"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate pre-registered evidence for a future independent real-1m repair source")
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--source-tree-root")
    parser.add_argument("--source-rows-file")
    parser.add_argument("--independence-evidence-file")
    parser.add_argument("--builder-file")
    parser.add_argument("--config-file")
    parser.add_argument("--output-file")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    evidence = json.loads(Path(args.evidence).read_text(encoding="utf-8"))
    result = validate_repair_evidence(
        evidence,
        source_tree_root=Path(args.source_tree_root) if args.source_tree_root else None,
        source_rows_file=Path(args.source_rows_file) if args.source_rows_file else None,
        independence_evidence_file=Path(args.independence_evidence_file) if args.independence_evidence_file else None,
        builder_file=Path(args.builder_file) if args.builder_file else None,
        config_file=Path(args.config_file) if args.config_file else None,
        output_file=Path(args.output_file) if args.output_file else None,
    )
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(str(exc))
        raise SystemExit(2)
