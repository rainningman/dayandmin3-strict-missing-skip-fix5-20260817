from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

STOP_INTERVAL = "STOP_CSI300_INTERVAL_SEMANTICS_UNPROVEN"
STOP_LINEAGE = "STOP_MEMBERSHIP_SOURCE_LINEAGE"
STOP_UNCLASSIFIED = "STOP_ROOT_CAUSE_UNCLASSIFIED"
STOP_OVERLAP = "STOP_ROOT_CAUSE_CLASSIFICATION_OVERLAP"
STOP_KEYSET = "STOP_ROOT_CAUSE_KEYSET_MISMATCH"

HEX = set("0123456789abcdef")
DEVELOPMENT_HARD_END = "2022-12-30"
TEST_START = "2023-01-05"
AUTHORITATIVE_MISSING_KEY_COUNT = 38
CSI300_COMPONENT_COUNT = 300


def _stop(code: str, message: str) -> RuntimeError:
    return RuntimeError(f"{code}: {message}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _is_sha256(value: Any) -> bool:
    text = str(value).lower()
    return len(text) == 64 and all(ch in HEX for ch in text)


def _normalize_instrument(value: Any) -> str:
    text = str(value).strip().upper()
    if not text:
        raise _stop(STOP_INTERVAL, "empty instrument code")
    return text


def _normalize_date(value: Any, *, label: str) -> str:
    text = str(value).strip()
    try:
        parsed = datetime.strptime(text, "%Y-%m-%d")
    except ValueError as exc:
        raise _stop(STOP_INTERVAL, f"invalid {label} date={value!r}") from exc
    return parsed.strftime("%Y-%m-%d")


def validate_universe_contract(contract: dict[str, Any]) -> None:
    if contract.get("universe_mode") != "STATIC_CSI300_300":
        raise _stop(STOP_LINEAGE, "unexpected universe_mode")
    if int(contract.get("coverage_denominator", -1)) != CSI300_COMPONENT_COUNT:
        raise _stop(STOP_LINEAGE, "coverage denominator must remain 300")
    if bool(contract.get("coverage_denominator_relaxed", True)):
        raise _stop(STOP_LINEAGE, "coverage denominator may not be relaxed")
    if bool(contract.get("inactive_member_may_be_removed_from_denominator", True)):
        raise _stop(STOP_LINEAGE, "inactive members may not be removed from denominator")
    if contract.get("membership_interval_is_data_availability_bound") is not False:
        raise _stop(STOP_LINEAGE, "membership interval must not be treated as a data-availability bound")
    if contract.get("inactive_member_may_be_synthetically_filled") is not False:
        raise _stop(STOP_LINEAGE, "inactive members may not be synthetically filled")

    membership_policy = contract.get("membership_interval_semantics")
    if not isinstance(membership_policy, dict):
        raise _stop(STOP_LINEAGE, "membership_interval_semantics must be an object")
    if int(membership_policy.get("csi300_unique_component_count", -1)) != CSI300_COMPONENT_COUNT:
        raise _stop(STOP_LINEAGE, "membership proof must hard-lock 300 unique CSI300 components")
    if membership_policy.get("pit_source_must_exact_match_all_static_rows") is not True:
        raise _stop(STOP_LINEAGE, "PIT membership source must exactly cover every static CSI300 row")
    if membership_policy.get("daily_trade_before_static_start_is_sufficient_proof") is not False:
        raise _stop(STOP_LINEAGE, "daily trading alone may not prove membership semantics")

    repair_policy = contract.get("repair_policy")
    if not isinstance(repair_policy, dict):
        raise _stop(STOP_LINEAGE, "repair_policy must be an object")
    if int(repair_policy.get("coverage_denominator", -1)) != CSI300_COMPONENT_COUNT:
        raise _stop(STOP_LINEAGE, "repair coverage denominator must remain 300")
    if repair_policy.get("repair_must_not_change_coverage_denominator") is not True:
        raise _stop(STOP_LINEAGE, "repair denominator immutability must be hard-locked")
    if repair_policy.get("daily_to_minute_synthesis_forbidden") is not True:
        raise _stop(STOP_LINEAGE, "daily-to-minute synthesis must remain forbidden")
    if repair_policy.get("independent_real_1m_source_required") is not True:
        raise _stop(STOP_LINEAGE, "repair must require an independent real 1m source")
    if repair_policy.get("repair_overlay_construction_allowed_in_this_candidate") is not False:
        raise _stop(STOP_LINEAGE, "repair construction must remain unauthorized")

    missing_policy = contract.get("feature_missing_data_policy")
    if not isinstance(missing_policy, dict):
        raise _stop(STOP_LINEAGE, "feature_missing_data_policy must be an object")
    if missing_policy.get("policy_id") != "SKIP_INSTRUMENT_DATE_NO_FILL_V1":
        raise _stop(STOP_LINEAGE, "strict missing-data skip policy id changed")
    if int(missing_policy.get("coverage_denominator", -1)) != CSI300_COMPONENT_COUNT:
        raise _stop(STOP_LINEAGE, "missing-data policy denominator must remain 300")
    if missing_policy.get("membership_interval_is_data_availability_bound") is not False:
        raise _stop(STOP_LINEAGE, "membership and data availability must remain decoupled")
    if missing_policy.get("incomplete_instrument_date_action") != "skipped_missing_data":
        raise _stop(STOP_LINEAGE, "incomplete instrument/date must be skipped_missing_data")
    if missing_policy.get("feature_calculation_allowed_only_for_complete_real_15m_input") is not True:
        raise _stop(STOP_LINEAGE, "feature calculation must require complete real 15m input")
    if int(missing_policy.get("required_real_15m_bars_per_day", -1)) != 15:
        raise _stop(STOP_LINEAGE, "missing-data policy must require 15 real bars/day")
    if int(missing_policy.get("required_sequence_days", -1)) != 3 or int(missing_policy.get("required_sequence_bars", -1)) != 45:
        raise _stop(STOP_LINEAGE, "missing-data policy must preserve T-2/T-1/T=45 bars")
    for field in (
        "previous_close_fill_forbidden",
        "daily_frequency_substitution_forbidden",
        "synthetic_feature_row_forbidden",
        "skip_must_not_change_coverage_denominator",
    ):
        if missing_policy.get(field) is not True:
            raise _stop(STOP_LINEAGE, f"missing-data hard lock changed: {field}")
    required_skip_fields = {"instrument", "date", "missing_type", "actual_bar_count", "last_timestamp"}
    if set(missing_policy.get("required_skip_audit_fields") or []) != required_skip_fields:
        raise _stop(STOP_LINEAGE, "skipped_missing_data audit fields changed")

    root_policy = contract.get("root_cause_policy")
    if not isinstance(root_policy, dict):
        raise _stop(STOP_LINEAGE, "root_cause_policy must be an object")
    if root_policy.get("authoritative_missing_keyset_required") is not True:
        raise _stop(STOP_LINEAGE, "authoritative missing-keyset binding is required")
    if int(root_policy.get("authoritative_missing_key_count", -1)) != AUTHORITATIVE_MISSING_KEY_COUNT:
        raise _stop(STOP_LINEAGE, "authoritative missing-key count must remain 38")
    if root_policy.get("classification_must_be_complete_for_every_missing_instrument_date") is not True:
        raise _stop(STOP_LINEAGE, "root-cause classification completeness must remain hard-locked")
    if root_policy.get("classification_must_be_mutually_exclusive") is not True:
        raise _stop(STOP_LINEAGE, "root-cause classification exclusivity must remain hard-locked")

    if contract.get("development_read_hard_end") != DEVELOPMENT_HARD_END:
        raise _stop(STOP_LINEAGE, f"development_read_hard_end must remain {DEVELOPMENT_HARD_END}")
    if contract.get("test_start") != TEST_START:
        raise _stop(STOP_LINEAGE, f"test_start must remain {TEST_START}")
    if contract.get("test_access_locked") is not True:
        raise _stop(STOP_LINEAGE, "Test access must remain locked")


def tree_sha256(root: Path) -> str:
    if not root.is_dir():
        raise _stop(STOP_INTERVAL, f"lineage source tree does not exist: {root}")
    files = sorted(item for item in root.rglob("*") if item.is_file())
    if not files:
        raise _stop(STOP_INTERVAL, f"lineage source tree is empty: {root}")
    h = hashlib.sha256()
    for path in files:
        rel = path.relative_to(root).as_posix().encode("utf-8")
        digest = sha256_file(path).encode("ascii")
        h.update(len(rel).to_bytes(8, "big"))
        h.update(rel)
        h.update(path.stat().st_size.to_bytes(8, "big"))
        h.update(digest)
    return h.hexdigest()


def _require_file(path: Path | None, *, label: str, stop_code: str = STOP_INTERVAL) -> Path:
    if path is None:
        raise _stop(stop_code, f"{label} must be explicitly provided")
    if not path.is_file():
        raise _stop(stop_code, f"{label} does not exist or is not a file: {path}")
    return path


def _require_tree(path: Path | None, *, label: str) -> Path:
    if path is None:
        raise _stop(STOP_INTERVAL, f"{label} must be explicitly provided")
    if not path.is_dir():
        raise _stop(STOP_INTERVAL, f"{label} does not exist or is not a directory: {path}")
    return path


def _lineage_file(root: Path, relpath: Any, *, label: str) -> Path:
    text = str(relpath or "").strip()
    if not text:
        raise _stop(STOP_INTERVAL, f"missing {label} relative path")
    candidate = (root / text).resolve()
    resolved_root = root.resolve()
    try:
        candidate.relative_to(resolved_root)
    except ValueError as exc:
        raise _stop(STOP_INTERVAL, f"{label} escapes lineage source tree: {text}") from exc
    if not candidate.is_file():
        raise _stop(STOP_INTERVAL, f"{label} file missing from lineage tree: {text}")
    return candidate


def _read_csi300_rows(path: Path) -> list[tuple[str, str, str]]:
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except Exception as exc:
        raise _stop(STOP_INTERVAL, f"cannot decode csi300 file: {path}") from exc
    rows: list[tuple[str, str, str]] = []
    seen_instruments: set[str] = set()
    for line_no, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        parts = raw.split("\t")
        if len(parts) != 3:
            raise _stop(STOP_INTERVAL, f"csi300 line {line_no} must contain exactly instrument/start/end")
        instrument = _normalize_instrument(parts[0])
        start = _normalize_date(parts[1], label="csi300 start")
        end = _normalize_date(parts[2], label="csi300 end")
        if start > end:
            raise _stop(STOP_INTERVAL, f"csi300 start>end for {instrument}")
        if instrument in seen_instruments:
            raise _stop(STOP_INTERVAL, f"duplicate csi300 instrument={instrument}")
        seen_instruments.add(instrument)
        rows.append((instrument, start, end))
    if len(rows) != CSI300_COMPONENT_COUNT or len(seen_instruments) != CSI300_COMPONENT_COUNT:
        raise _stop(
            STOP_INTERVAL,
            f"csi300 must contain exactly 300 unique components; rows={len(rows)} unique={len(seen_instruments)}",
        )
    return sorted(rows)


def _read_pit_membership_rows(path: Path) -> list[tuple[str, str, str]]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            columns = list(reader.fieldnames or [])
            if columns != ["instrument", "start", "end"]:
                raise _stop(STOP_INTERVAL, f"PIT membership columns must be exact instrument,start,end; got={columns}")
            raw_rows = list(reader)
    except RuntimeError:
        raise
    except Exception as exc:
        raise _stop(STOP_INTERVAL, f"cannot parse PIT membership source: {path}") from exc
    if not raw_rows:
        raise _stop(STOP_INTERVAL, "PIT membership source is empty")
    rows: list[tuple[str, str, str]] = []
    seen_rows: set[tuple[str, str, str]] = set()
    for row_no, row in enumerate(raw_rows, start=2):
        instrument = _normalize_instrument(row.get("instrument"))
        start = _normalize_date(row.get("start"), label="PIT start")
        end = _normalize_date(row.get("end"), label="PIT end")
        if start > end:
            raise _stop(STOP_INTERVAL, f"PIT start>end at row {row_no} for {instrument}")
        key = (instrument, start, end)
        if key in seen_rows:
            raise _stop(STOP_INTERVAL, f"duplicate PIT membership row={key}")
        seen_rows.add(key)
        rows.append(key)
    return sorted(rows)


def derive_membership_payload(
    csi300_rows: Iterable[tuple[str, str, str]],
    pit_rows: Iterable[tuple[str, str, str]],
) -> dict[str, Any]:
    csi_rows = sorted(csi300_rows)
    pit_sorted = sorted(pit_rows)
    if len(csi_rows) != CSI300_COMPONENT_COUNT:
        raise _stop(STOP_INTERVAL, f"derived CSI300 membership row count must be 300, got={len(csi_rows)}")
    pit_set = set(pit_sorted)
    missing = [row for row in csi_rows if row not in pit_set]
    if missing:
        raise _stop(STOP_INTERVAL, f"PIT membership source does not exactly cover static CSI300 rows; missing={missing[:10]}")
    payload_rows = [[instrument, start, end] for instrument, start, end in csi_rows]
    return {
        "schema_version": 1,
        "derivation": "STATIC_CSI300_EXACT_ROWS_FROM_PIT_MEMBERSHIP_SOURCE_V1",
        "semantic_statement": "start/end are index membership intervals, not security data-availability bounds",
        "csi300_component_count": CSI300_COMPONENT_COUNT,
        "pit_source_row_count": len(pit_sorted),
        "matched_component_count": CSI300_COMPONENT_COUNT,
        "rows": payload_rows,
        "rows_sha256": sha256_json(payload_rows),
    }


def validate_membership_evidence(
    evidence: dict[str, Any],
    *,
    contract: dict[str, Any],
    membership_evidence_file: Path | None = None,
    csi300_file: Path | None = None,
    pit_membership_source: Path | None = None,
    lineage_source_tree_root: Path | None = None,
) -> dict[str, Any]:
    """Validate real-file-backed, row-derived proof of CSI300 start/end membership semantics."""
    validate_universe_contract(contract)

    evidence_file = _require_file(membership_evidence_file, label="membership evidence file")
    csi_file = _require_file(csi300_file, label="csi300 file")
    pit_file = _require_file(pit_membership_source, label="PIT membership source")
    lineage_root = _require_tree(lineage_source_tree_root, label="lineage source tree")

    try:
        evidence_from_disk = json.loads(evidence_file.read_text(encoding="utf-8"))
    except Exception as exc:
        raise _stop(STOP_INTERVAL, f"membership evidence file is not valid JSON: {evidence_file}") from exc
    if sha256_json(evidence_from_disk) != sha256_json(evidence):
        raise _stop(STOP_INTERVAL, "membership evidence object does not match supplied evidence file")

    required = {
        "schema_version",
        "claim",
        "csi300_file_sha256",
        "source_lineage",
        "pit_membership_source_sha256",
        "pit_membership_payload",
        "pit_membership_payload_sha256",
    }
    missing = sorted(required.difference(evidence))
    if missing:
        raise _stop(STOP_INTERVAL, f"missing membership evidence fields={missing}")
    if evidence.get("claim") != "CSI300_MEMBERSHIP_INTERVAL":
        raise _stop(STOP_INTERVAL, "required claim CSI300_MEMBERSHIP_INTERVAL not proven")
    if bool(evidence.get("proof_is_daily_trade_only", False)):
        raise _stop(STOP_INTERVAL, "daily trade before static start is insufficient to prove membership semantics")

    lineage = evidence.get("source_lineage")
    if not isinstance(lineage, dict):
        raise _stop(STOP_INTERVAL, "source_lineage must be an object")
    for key in ("source_tree_sha256", "generator_or_extractor_sha256", "config_or_query_sha256"):
        if not _is_sha256(lineage.get(key)):
            raise _stop(STOP_INTERVAL, f"invalid or missing {key}")
    if not str(lineage.get("source_description", "")).strip():
        raise _stop(STOP_INTERVAL, "source_description is required")
    for key in ("csi300_file_sha256", "pit_membership_source_sha256", "pit_membership_payload_sha256"):
        if not _is_sha256(evidence.get(key)):
            raise _stop(STOP_INTERVAL, f"invalid or missing {key}")

    actual_evidence_file_hash = sha256_file(evidence_file)
    actual_csi_hash = sha256_file(csi_file)
    actual_pit_source_hash = sha256_file(pit_file)
    actual_tree_hash = tree_sha256(lineage_root)
    if actual_csi_hash != str(evidence["csi300_file_sha256"]).lower():
        raise _stop(STOP_INTERVAL, "csi300 content hash mismatch")
    if actual_pit_source_hash != str(evidence["pit_membership_source_sha256"]).lower():
        raise _stop(STOP_INTERVAL, "PIT membership source hash mismatch")
    if actual_tree_hash != str(lineage["source_tree_sha256"]).lower():
        raise _stop(STOP_INTERVAL, "membership source-tree hash mismatch")

    generator_file = _lineage_file(
        lineage_root, lineage.get("generator_or_extractor_relpath"), label="generator_or_extractor"
    )
    config_file = _lineage_file(lineage_root, lineage.get("config_or_query_relpath"), label="config_or_query")
    actual_generator_hash = sha256_file(generator_file)
    actual_config_hash = sha256_file(config_file)
    if actual_generator_hash != str(lineage["generator_or_extractor_sha256"]).lower():
        raise _stop(STOP_INTERVAL, "generator/extractor hash mismatch")
    if actual_config_hash != str(lineage["config_or_query_sha256"]).lower():
        raise _stop(STOP_INTERVAL, "config/query hash mismatch")

    csi_rows = _read_csi300_rows(csi_file)
    pit_rows = _read_pit_membership_rows(pit_file)
    derived_payload = derive_membership_payload(csi_rows, pit_rows)
    actual_payload_hash = sha256_json(derived_payload)
    if evidence.get("pit_membership_payload") != derived_payload:
        raise _stop(STOP_INTERVAL, "PIT membership payload is not the deterministic row-level derivation of source files")
    if actual_payload_hash != str(evidence["pit_membership_payload_sha256"]).lower():
        raise _stop(STOP_INTERVAL, "PIT membership payload hash mismatch")

    return {
        "status": "PASS",
        "membership_interval_semantics": "CSI300_MEMBERSHIP_INTERVAL",
        "membership_evidence_file_sha256": actual_evidence_file_hash,
        "csi300_file_sha256": actual_csi_hash,
        "csi300_unique_component_count": len(csi_rows),
        "pit_membership_source_sha256": actual_pit_source_hash,
        "pit_membership_source_row_count": len(pit_rows),
        "pit_membership_payload_sha256": actual_payload_hash,
        "matched_component_count": derived_payload["matched_component_count"],
        "source_tree_sha256": actual_tree_hash,
        "generator_or_extractor_sha256": actual_generator_hash,
        "config_or_query_sha256": actual_config_hash,
        "source_lineage_sha256": sha256_json(lineage),
    }


def _canonical_missing_key(instrument: Any, date_value: Any, *, stop_code: str = STOP_KEYSET) -> tuple[str, str]:
    instrument_text = str(instrument).strip().upper()
    if not instrument_text:
        raise _stop(stop_code, "empty authoritative instrument")
    date_text = str(date_value).strip()
    try:
        parsed = datetime.strptime(date_text, "%Y-%m-%d")
    except ValueError as exc:
        raise _stop(stop_code, f"invalid authoritative date={date_value!r}") from exc
    if parsed.strftime("%Y-%m-%d") > DEVELOPMENT_HARD_END:
        raise _stop(stop_code, f"authoritative missing key exceeds development hard end: {(instrument_text, date_text)}")
    return instrument_text, parsed.strftime("%Y-%m-%d")


def validate_authoritative_missing_keyset(
    keyset_file: Path | None,
    manifest_file: Path | None,
) -> dict[str, Any]:
    key_path = _require_file(keyset_file, label="authoritative missing-keyset file", stop_code=STOP_KEYSET)
    manifest_path = _require_file(manifest_file, label="authoritative missing-keyset manifest", stop_code=STOP_KEYSET)
    try:
        with key_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            columns = list(reader.fieldnames or [])
            if columns != ["instrument", "date"]:
                raise _stop(STOP_KEYSET, f"authoritative keyset columns must be instrument,date; got={columns}")
            raw_rows = list(reader)
    except RuntimeError:
        raise
    except Exception as exc:
        raise _stop(STOP_KEYSET, f"cannot parse authoritative missing-keyset: {key_path}") from exc
    keys: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for row in raw_rows:
        key = _canonical_missing_key(row.get("instrument"), row.get("date"))
        if key in seen:
            raise _stop(STOP_KEYSET, f"duplicate authoritative missing key={key}")
        seen.add(key)
        keys.append(key)
    if len(keys) != AUTHORITATIVE_MISSING_KEY_COUNT:
        raise _stop(STOP_KEYSET, f"authoritative missing-key count must be 38, got={len(keys)}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise _stop(STOP_KEYSET, f"authoritative missing-keyset manifest is invalid JSON: {manifest_path}") from exc
    required = {
        "schema_version",
        "artifact_type",
        "keyset_sha256",
        "canonical_keyset_sha256",
        "key_count",
        "coverage_denominator",
        "development_read_hard_end",
        "test_start",
    }
    missing = sorted(required.difference(manifest))
    if missing:
        raise _stop(STOP_KEYSET, f"authoritative missing-keyset manifest missing fields={missing}")
    if int(manifest.get("schema_version", -1)) != 1:
        raise _stop(STOP_KEYSET, "authoritative missing-keyset schema_version must be 1")
    if manifest.get("artifact_type") != "MODEL_B_AUTHORITATIVE_MISSING_KEYSET":
        raise _stop(STOP_KEYSET, "unexpected authoritative missing-keyset artifact_type")
    if int(manifest.get("key_count", -1)) != AUTHORITATIVE_MISSING_KEY_COUNT:
        raise _stop(STOP_KEYSET, "manifest key_count must remain 38")
    if int(manifest.get("coverage_denominator", -1)) != CSI300_COMPONENT_COUNT:
        raise _stop(STOP_KEYSET, "authoritative keyset coverage denominator must remain 300")
    if manifest.get("development_read_hard_end") != DEVELOPMENT_HARD_END:
        raise _stop(STOP_KEYSET, "authoritative keyset development hard end mismatch")
    if manifest.get("test_start") != TEST_START:
        raise _stop(STOP_KEYSET, "authoritative keyset Test start mismatch")
    actual_file_hash = sha256_file(key_path)
    canonical_rows = [[instrument, date] for instrument, date in sorted(keys)]
    canonical_hash = sha256_json(canonical_rows)
    if actual_file_hash != str(manifest.get("keyset_sha256", "")).lower():
        raise _stop(STOP_KEYSET, "authoritative missing-keyset file hash mismatch")
    if canonical_hash != str(manifest.get("canonical_keyset_sha256", "")).lower():
        raise _stop(STOP_KEYSET, "authoritative canonical keyset hash mismatch")
    return {
        "status": "PASS",
        "keys": set(keys),
        "key_count": len(keys),
        "keyset_sha256": actual_file_hash,
        "canonical_keyset_sha256": canonical_hash,
        "manifest_sha256": sha256_file(manifest_path),
    }


def classify_missing_record(record: dict[str, Any], *, membership_semantics_proven: bool) -> str:
    """Classify one missing (instrument,date). Any overlap or gap is a hard STOP."""
    required = {
        "instrument", "date", "static_active_on_date", "daily_traded",
        "minute_row_count", "minute_finite_ohlcva_rows",
    }
    missing = sorted(required.difference(record))
    if missing:
        raise _stop(STOP_UNCLASSIFIED, f"missing evidence fields={missing}")

    static_active = bool(record["static_active_on_date"])
    daily_traded = bool(record["daily_traded"])
    minute_rows = int(record["minute_row_count"])
    finite_rows = int(record["minute_finite_ohlcva_rows"])
    if minute_rows < 0 or finite_rows < 0 or finite_rows > minute_rows:
        raise _stop(STOP_UNCLASSIFIED, "invalid minute evidence counts")

    candidates: list[str] = []
    if (not static_active) and (not daily_traded) and minute_rows == 0:
        candidates.append("NOT_ACTIVE_ON_DATE")
    if (not static_active) and daily_traded:
        candidates.append(
            "TRADED_BEFORE_CSI300_MEMBERSHIP" if membership_semantics_proven else "INSTRUMENT_METADATA_CONTRADICTION"
        )
    if minute_rows > 0 and finite_rows == 0 and daily_traded:
        candidates.append("MINUTE_ALL_NONFINITE_BUT_DAILY_TRADED")

    if len(candidates) == 0:
        raise _stop(STOP_UNCLASSIFIED, f"no root-cause class for {(record['instrument'], record['date'])}")
    if len(candidates) > 1:
        raise _stop(STOP_OVERLAP, f"multiple root-cause classes for {(record['instrument'], record['date'])}: {candidates}")
    return candidates[0]


def audit_root_cause_records(
    records: Iterable[dict[str, Any]],
    *,
    membership_semantics_proven: bool,
    authoritative_missing_keys: set[tuple[str, str]] | None,
) -> dict[str, Any]:
    if authoritative_missing_keys is None:
        raise _stop(STOP_KEYSET, "authoritative missing-keyset is mandatory")
    if len(authoritative_missing_keys) != AUTHORITATIVE_MISSING_KEY_COUNT:
        raise _stop(STOP_KEYSET, f"authoritative missing-keyset must contain 38 unique keys, got={len(authoritative_missing_keys)}")

    rows = list(records)
    seen: set[tuple[str, str]] = set()
    counts: dict[str, int] = {}
    classified: list[dict[str, Any]] = []
    unresolved_membership = 0
    for row in rows:
        key = _canonical_missing_key(row.get("instrument", ""), row.get("date", ""), stop_code=STOP_UNCLASSIFIED)
        if key in seen:
            raise _stop(STOP_OVERLAP, f"duplicate instrument/date evidence row={key}")
        seen.add(key)
        root_cause = classify_missing_record(row, membership_semantics_proven=membership_semantics_proven)
        if root_cause == "INSTRUMENT_METADATA_CONTRADICTION":
            unresolved_membership += 1
        counts[root_cause] = counts.get(root_cause, 0) + 1
        classified.append({**row, "instrument": key[0], "date": key[1], "root_cause": root_cause})

    missing = sorted(authoritative_missing_keys - seen)
    extra = sorted(seen - authoritative_missing_keys)
    if missing or extra or len(rows) != AUTHORITATIVE_MISSING_KEY_COUNT:
        raise _stop(STOP_KEYSET, f"root-cause rows do not exactly match authoritative missing-keyset; missing={missing[:10]} extra={extra[:10]}")

    status = "PASS"
    stop_code = None
    if unresolved_membership:
        status = "BLOCKED"
        stop_code = STOP_INTERVAL
    return {
        "status": status,
        "stop_code": stop_code,
        "row_count": len(rows),
        "classified_row_count": len(classified),
        "unclassified_count": 0,
        "duplicate_assignment_count": 0,
        "counts": counts,
        "membership_semantics_proven": bool(membership_semantics_proven),
        "coverage_denominator": CSI300_COMPONENT_COUNT,
        "authoritative_missing_key_count": len(authoritative_missing_keys),
        "authoritative_missing_keys_sha256": sha256_json([[a, b] for a, b in sorted(authoritative_missing_keys)]),
        "classified": classified,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only CSI300 interval-semantics and root-cause evidence validator")
    parser.add_argument("--universe-contract", required=True)
    parser.add_argument("--membership-evidence")
    parser.add_argument("--csi300-file")
    parser.add_argument("--pit-membership-source")
    parser.add_argument("--lineage-source-tree-root")
    parser.add_argument("--root-cause-json")
    parser.add_argument("--authoritative-missing-keyset")
    parser.add_argument("--authoritative-missing-keyset-manifest")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    contract = json.loads(Path(args.universe_contract).read_text(encoding="utf-8"))
    validate_universe_contract(contract)

    supplied = {
        "membership_evidence": args.membership_evidence,
        "csi300_file": args.csi300_file,
        "pit_membership_source": args.pit_membership_source,
        "lineage_source_tree_root": args.lineage_source_tree_root,
    }
    missing_runtime = sorted(key for key, value in supplied.items() if not value)
    if missing_runtime:
        raise _stop(STOP_INTERVAL, f"real membership proof inputs are mandatory; missing={missing_runtime}")

    evidence_path = Path(args.membership_evidence)
    try:
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise _stop(STOP_INTERVAL, f"cannot read membership evidence file: {evidence_path}") from exc

    membership_audit = validate_membership_evidence(
        evidence,
        contract=contract,
        membership_evidence_file=evidence_path,
        csi300_file=Path(args.csi300_file),
        pit_membership_source=Path(args.pit_membership_source),
        lineage_source_tree_root=Path(args.lineage_source_tree_root),
    )

    result: dict[str, Any] = {
        "membership_audit": membership_audit,
        "membership_semantics_proven": True,
        "coverage_denominator": CSI300_COMPONENT_COUNT,
    }
    if args.root_cause_json:
        if not args.authoritative_missing_keyset or not args.authoritative_missing_keyset_manifest:
            raise _stop(STOP_KEYSET, "root-cause audit requires authoritative missing-keyset file and manifest")
        authoritative = validate_authoritative_missing_keyset(
            Path(args.authoritative_missing_keyset),
            Path(args.authoritative_missing_keyset_manifest),
        )
        payload = json.loads(Path(args.root_cause_json).read_text(encoding="utf-8"))
        records = payload["records"] if isinstance(payload, dict) else payload
        result["authoritative_missing_keyset_audit"] = {k: v for k, v in authoritative.items() if k != "keys"}
        result["root_cause_audit"] = audit_root_cause_records(
            records,
            membership_semantics_proven=True,
            authoritative_missing_keys=authoritative["keys"],
        )
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(str(exc))
        raise SystemExit(2)
