from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

FIELDS: tuple[str, ...] = ("open", "high", "low", "close", "volume", "amount")
STOP_PREFIX = "STOP_MODEL_B_PROVIDER_BUILD"
STOP_NO_1M = "STOP_NO_1M_DATA"
STOP_CONTENT = "STOP_CONTENT_ADDRESS_MISMATCH"
STOP_TEST = "STOP_TEST_ACCESS_LOCK"
STOP_SEMANTICS = "STOP_1M_TO_15M_SEMANTICS"
STOP_QUALITY = "STOP_PROVIDER_QUALITY"
DEVELOPMENT_HARD_END = pd.Timestamp("2022-12-30")

LEGACY_WINDOWS: tuple[tuple[str, str, str], ...] = (
    ("09:31", "09:45", "09:45"),
    ("09:46", "10:00", "10:00"),
    ("10:01", "10:15", "10:15"),
    ("10:16", "10:30", "10:30"),
    ("10:31", "10:45", "10:45"),
    ("10:46", "11:00", "11:00"),
    ("11:01", "11:15", "11:15"),
    ("11:16", "11:30", "11:30"),
    ("13:01", "13:15", "13:15"),
    ("13:16", "13:30", "13:30"),
    ("13:31", "13:45", "13:45"),
    ("13:46", "14:00", "14:00"),
    ("14:01", "14:15", "14:15"),
    ("14:16", "14:30", "14:30"),
    ("14:31", "14:45", "14:45"),
)

MODEL_B_BARS_PER_DAY = 15
MODEL_B_SEQUENCE_DAYS = 3
MODEL_B_SEQUENCE_BARS = 45
MODEL_B_FIELDS_PER_BAR = 6
MODEL_B_SEQUENCE_DIMS = 270
MODEL_B_RAW31_DIMS = 31
MODEL_B_TOTAL_DIMS = 301
STRICT_MISSING_DATA_POLICY = "SKIP_INSTRUMENT_DATE_NO_FILL_V1"
SKIPPED_MISSING_DATA = "SKIPPED_MISSING_DATA"
EXPECTED_LABEL_DEFINITION = "label = close(T+1) / close(T) - 1；标签不得进入T日14:45输入"
EXPECTED_WINDOW_CONTRACT = "T-2、T-1、T各15根15分钟Bar，共45根；序列270维 + RAW31 = 301维"
EXPECTED_SPLITS = {
    "train": "2016-01-04 ~ 2022-06-30",
    "purge_1": "2022-07-01 ~ 2022-07-04",
    "valid": "2022-07-05 ~ 2022-12-30",
    "purge_2": "2023-01-03 ~ 2023-01-04",
    "test": "2023-01-05 ~ 2026-01-05",
}


def validate_experiment_contract(contract: Mapping[str, Any]) -> dict[str, Any]:
    if contract.get("feature_cutoff") != "T日 14:45:00 Asia/Shanghai；任何模型输入不得晚于此时点":
        raise ProviderBuildError(f"{STOP_SEMANTICS}: experiment feature_cutoff changed")
    if contract.get("label_definition") != EXPECTED_LABEL_DEFINITION:
        raise ProviderBuildError(f"{STOP_SEMANTICS}: T+1 label isolation contract changed")
    if contract.get("window") != EXPECTED_WINDOW_CONTRACT:
        raise ProviderBuildError(f"{STOP_SEMANTICS}: 45-bar/270+31=301 window contract changed")
    splits = contract.get("splits") or {}
    for key, expected in EXPECTED_SPLITS.items():
        if splits.get(key) != expected:
            raise ProviderBuildError(f"{STOP_SEMANTICS}: split {key} changed: {splits.get(key)!r}")
    if MODEL_B_BARS_PER_DAY * MODEL_B_SEQUENCE_DAYS != MODEL_B_SEQUENCE_BARS:
        raise ProviderBuildError(f"{STOP_SEMANTICS}: internal 45-bar contract invalid")
    if MODEL_B_SEQUENCE_BARS * MODEL_B_FIELDS_PER_BAR != MODEL_B_SEQUENCE_DIMS:
        raise ProviderBuildError(f"{STOP_SEMANTICS}: internal 270-dimension contract invalid")
    if MODEL_B_SEQUENCE_DIMS + MODEL_B_RAW31_DIMS != MODEL_B_TOTAL_DIMS:
        raise ProviderBuildError(f"{STOP_SEMANTICS}: internal 301-dimension contract invalid")
    return {
        "bars_per_day": MODEL_B_BARS_PER_DAY,
        "sequence_bars": MODEL_B_SEQUENCE_BARS,
        "sequence_dims": MODEL_B_SEQUENCE_DIMS,
        "raw31_dims": MODEL_B_RAW31_DIMS,
        "total_dims": MODEL_B_TOTAL_DIMS,
        "label_horizon": "T+1",
        "label_is_model_input": False,
        "train_end": "2022-06-30",
        "valid_end": "2022-12-30",
        "test_start": "2023-01-05",
    }


class ProviderBuildError(RuntimeError):
    pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(payload: Any) -> str:
    return sha256_bytes(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False, float_format="%.17g")
    os.replace(tmp, path)


def atomic_copy_bytes(source: Path, destination: Path, *, expected_sha256: str | None = None) -> None:
    """Atomically copy a small contract file without newline/text normalization."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".tmp")
    try:
        tmp.write_bytes(source.read_bytes())
        actual_sha256 = sha256_file(tmp)
        expected = expected_sha256 or sha256_file(source)
        if actual_sha256 != expected:
            raise ProviderBuildError(
                f"{STOP_CONTENT}: atomic byte copy hash mismatch "
                f"source={expected} staged={actual_sha256}"
            )
        os.replace(tmp, destination)
    finally:
        if tmp.exists():
            tmp.unlink()


def normalize_instrument(value: Any) -> str:
    text = str(value).strip().upper()
    if not text or text == "NAN":
        raise ProviderBuildError(f"{STOP_PREFIX}: invalid instrument={value!r}")
    return text


def expected_minutes(day: pd.Timestamp) -> pd.DatetimeIndex:
    day = pd.Timestamp(day).normalize()
    result: list[pd.Timestamp] = []
    for start_label, end_label, _ in LEGACY_WINDOWS:
        start = pd.Timestamp(f"{day.date()} {start_label}")
        end = pd.Timestamp(f"{day.date()} {end_label}")
        result.extend(pd.date_range(start, end, freq="1min").tolist())
    index = pd.DatetimeIndex(result)
    if len(index) != 225 or len(index.unique()) != 225:
        raise ProviderBuildError(f"{STOP_SEMANTICS}: expected minute coordinate contract is not 225 unique rows")
    if index.max() > pd.Timestamp(f"{day.date()} 14:45:00"):
        raise ProviderBuildError(f"{STOP_SEMANTICS}: source minute coordinate exceeds 14:45")
    return index


def legacy_window_payload() -> list[dict[str, str]]:
    payload = []
    for start, end, bar_end in LEGACY_WINDOWS:
        payload.append({"window_start": start, "window_end": end, "bar_end": bar_end})
    return payload


def normalize_qlib_1m_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ProviderBuildError(f"{STOP_NO_1M}: D.features returned no rows")
    work = frame.copy()
    if isinstance(work.index, pd.MultiIndex):
        work = work.reset_index()
    elif work.index.name in {"datetime", "instrument"}:
        work = work.reset_index()
    rename: dict[Any, str] = {}
    for column in work.columns:
        name = str(column)
        plain = name[1:] if name.startswith("$") else name
        if plain.lower() in {"instrument", "datetime", *FIELDS}:
            rename[column] = plain.lower()
    work = work.rename(columns=rename)
    required = {"instrument", "datetime", *FIELDS}
    missing = sorted(required.difference(work.columns))
    if missing:
        raise ProviderBuildError(f"{STOP_NO_1M}: missing Qlib columns={missing}")
    work = work.loc[:, ["instrument", "datetime", *FIELDS]].copy()
    work["instrument"] = work["instrument"].map(normalize_instrument)
    work["datetime"] = pd.to_datetime(work["datetime"], errors="raise")
    for field in FIELDS:
        work[field] = pd.to_numeric(work[field], errors="coerce")
    # Keep duplicate minute rows here.  Once instrument+datetime have been
    # parsed they are attributable to a concrete (instrument, date), so the
    # strict-skip policy handles them locally in aggregate_instrument_day().
    # Only unassignable schema/parse/contract failures are global STOPs.
    work = work.sort_values(["instrument", "datetime"], kind="mergesort").reset_index(drop=True)
    return work


def canonical_source_day_hash(frame: pd.DataFrame) -> str:
    if frame.empty:
        return sha256_json({"rows": 0})
    work = frame.loc[:, ["instrument", "datetime", *FIELDS]].copy()
    work["instrument"] = work["instrument"].astype(str).str.upper()
    work["datetime"] = pd.to_datetime(work["datetime"], errors="raise")
    work = work.sort_values(["instrument", "datetime"], kind="mergesort").reset_index(drop=True)
    row_hashes = pd.util.hash_pandas_object(work, index=False, categorize=False).to_numpy(dtype=np.uint64)
    h = hashlib.sha256()
    h.update(json.dumps({"columns": list(work.columns), "rows": len(work)}, sort_keys=True).encode("utf-8"))
    h.update(row_hashes.tobytes())
    return h.hexdigest()


def _slot_times(day: pd.Timestamp, start_label: str, end_label: str) -> pd.DatetimeIndex:
    return pd.date_range(
        pd.Timestamp(f"{pd.Timestamp(day).date()} {start_label}"),
        pd.Timestamp(f"{pd.Timestamp(day).date()} {end_label}"),
        freq="1min",
    )


def aggregate_instrument_day(frame: pd.DataFrame, *, day: pd.Timestamp, instrument: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate one instrument/day only when all 225 required 1m rows are usable.

    New hard rule: any missing/partial/non-finite source minute makes the whole
    (instrument, date) ineligible.  No previous-close fill, daily substitution,
    or synthetic 15m row is permitted.
    """
    day = pd.Timestamp(day).normalize()
    instrument = normalize_instrument(instrument)
    group = frame.loc[(frame["instrument"] == instrument) & (frame["datetime"].dt.normalize() == day)].copy()
    group = group.sort_values("datetime", kind="mergesort")
    expected = expected_minutes(day)
    last_timestamp = None if group.empty else pd.Timestamp(group["datetime"].max()).isoformat()

    duplicated = group.duplicated(["instrument", "datetime"], keep=False) if not group.empty else pd.Series(dtype=bool)
    duplicate_times = (
        sorted(pd.to_datetime(group.loc[duplicated, "datetime"]).drop_duplicates().tolist())
        if not group.empty and bool(duplicated.any())
        else []
    )
    unexpected_times = (
        sorted(pd.to_datetime(group.loc[~group["datetime"].isin(expected), "datetime"]).drop_duplicates().tolist())
        if not group.empty
        else []
    )

    audit: dict[str, Any] = {
        "date": str(day.date()),
        "instrument": instrument,
        "raw_row_count": int(len(group)),
        "duplicate_count": int(duplicated.sum()) if not group.empty else 0,
        "duplicate_key_count": int(len(duplicate_times)),
        "duplicate_timestamps": [pd.Timestamp(value).isoformat() for value in duplicate_times],
        "unexpected_minute_count": int(len(unexpected_times)),
        "unexpected_minute_timestamps": [pd.Timestamp(value).isoformat() for value in unexpected_times],
        "actual_bar_count": 0,
        "real_bar_count": 0,
        "filled_bar_count": 0,
        "last_timestamp": last_timestamp,
        "status": SKIPPED_MISSING_DATA,
        "disposition": "skipped_missing_data",
        "feature_calculation_allowed": False,
        "reason": "",
        "missing_type": "",
        "source_end": last_timestamp,
    }
    if group.empty:
        audit["reason"] = audit["missing_type"] = "NO_1M_DATA"
        return pd.DataFrame(columns=["date", "instrument", "datetime", *FIELDS, "bar_status"]), audit

    # Duplicate and unexpected minute coordinates are attributable to this
    # concrete (instrument, date), so they must skip only this day instead of
    # aborting the full CSI300 run.  They never enter 15m/301 eligibility.
    if duplicate_times:
        audit["reason"] = audit["missing_type"] = "DUPLICATE_MINUTE_COORDINATE"
        return pd.DataFrame(columns=["date", "instrument", "datetime", *FIELDS, "bar_status"]), audit
    if unexpected_times:
        audit["reason"] = audit["missing_type"] = "UNEXPECTED_MINUTE_COORDINATE"
        return pd.DataFrame(columns=["date", "instrument", "datetime", *FIELDS, "bar_status"]), audit

    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    for slot_index, (start_label, end_label, bar_end_label) in enumerate(LEGACY_WINDOWS):
        slot_times = _slot_times(day, start_label, end_label)
        part = group.loc[group["datetime"].isin(slot_times)].copy().sort_values("datetime", kind="mergesort")
        actual_times = pd.DatetimeIndex(part["datetime"].tolist())
        if len(part) != 15 or not actual_times.equals(slot_times):
            if part.empty and slot_index == 0:
                failures.append("FIRST_SLOT_MISSING")
            elif part.empty:
                failures.append(f"MISSING_SLOT_{bar_end_label}")
            else:
                failures.append(f"PARTIAL_SLOT_{bar_end_label}")
            continue
        numeric = part.loc[:, list(FIELDS)].to_numpy(dtype=np.float64)
        if not np.isfinite(numeric).all():
            failures.append(f"INVALID_OHLCVA_{bar_end_label}")
            continue
        values = {
            "open": float(part.iloc[0]["open"]),
            "high": float(part["high"].max()),
            "low": float(part["low"].min()),
            "close": float(part.iloc[-1]["close"]),
            "volume": float(part["volume"].astype(np.float64).sum()),
            "amount": float(part["amount"].astype(np.float64).sum()),
        }
        if values["high"] < max(values["open"], values["close"], values["low"]):
            failures.append(f"INVALID_AGGREGATED_OHLC_{bar_end_label}")
            continue
        if values["low"] > min(values["open"], values["close"], values["high"]):
            failures.append(f"INVALID_AGGREGATED_OHLC_{bar_end_label}")
            continue
        bar_end = pd.Timestamp(f"{day.date()} {bar_end_label}")
        if pd.Timestamp(part["datetime"].max()) != bar_end or bar_end > pd.Timestamp(f"{day.date()} 14:45:00"):
            raise ProviderBuildError(f"{STOP_SEMANTICS}: source_end/bar_end cutoff violation {instrument} {bar_end}")
        rows.append({"date": str(day.date()), "instrument": instrument, "datetime": bar_end, **values, "bar_status": "REAL"})

    audit["actual_bar_count"] = int(len(rows))
    audit["real_bar_count"] = int(len(rows))
    if failures or len(rows) != MODEL_B_BARS_PER_DAY:
        missing_type = failures[0] if failures else f"INCOMPLETE_15M_BAR_COUNT_{len(rows)}"
        audit["reason"] = audit["missing_type"] = missing_type
        # Hard skip: discard even otherwise valid bars for this instrument/day.
        return pd.DataFrame(columns=["date", "instrument", "datetime", *FIELDS, "bar_status"]), audit

    result = pd.DataFrame(rows)
    if result["datetime"].dt.strftime("%H:%M").tolist() != [item[2] for item in LEGACY_WINDOWS]:
        raise ProviderBuildError(f"{STOP_SEMANTICS}: {instrument} {day.date()} did not produce exact 15-bar contract")
    audit["status"] = "VALID"
    audit["disposition"] = "feature_input_complete"
    audit["feature_calculation_allowed"] = True
    audit["reason"] = ""
    audit["missing_type"] = ""
    return result, audit


def feature_row_eligibility(
    bars: pd.DataFrame,
    *,
    instrument: str,
    trade_dates: Sequence[pd.Timestamp],
) -> dict[str, Any]:
    """Pure pre-301 gate: T-2/T-1/T must each contain exactly 15 REAL bars.

    This function never creates a feature vector.  It only decides whether the
    downstream 45-bar/270+RAW31=301 calculation is allowed.
    """
    instrument = normalize_instrument(instrument)
    dates = [pd.Timestamp(value).normalize() for value in trade_dates]
    if len(dates) != MODEL_B_SEQUENCE_DAYS or len(set(dates)) != MODEL_B_SEQUENCE_DAYS:
        raise ProviderBuildError(f"{STOP_SEMANTICS}: feature eligibility requires exactly T-2/T-1/T")
    work = bars.copy()
    if not work.empty:
        work["instrument"] = work["instrument"].map(normalize_instrument)
        work["datetime"] = pd.to_datetime(work["datetime"], errors="raise")
    skipped: list[dict[str, Any]] = []
    for day in dates:
        group = work.loc[
            (work["instrument"] == instrument) & (work["datetime"].dt.normalize() == day)
        ].copy() if not work.empty else pd.DataFrame(columns=work.columns)
        actual_count = int(len(group))
        last_timestamp = None if group.empty else pd.Timestamp(group["datetime"].max()).isoformat()
        expected_labels = [pd.Timestamp(f"{day.date()} {bar_end}") for _, _, bar_end in LEGACY_WINDOWS]
        labels = sorted(pd.to_datetime(group["datetime"]).tolist()) if not group.empty else []
        real_only = bool(not group.empty and "bar_status" in group.columns and group["bar_status"].eq("REAL").all())
        finite = bool(not group.empty and np.isfinite(group.loc[:, list(FIELDS)].to_numpy(dtype=np.float64)).all())
        if actual_count != MODEL_B_BARS_PER_DAY or labels != expected_labels or not real_only or not finite:
            skipped.append({
                "instrument": instrument,
                "date": str(day.date()),
                "status": "skipped_missing_data",
                "missing_type": "INCOMPLETE_15M_FEATURE_INPUT",
                "actual_bar_count": actual_count,
                "last_timestamp": last_timestamp,
            })
    return {
        "instrument": instrument,
        "trade_dates": [str(day.date()) for day in dates],
        "feature_calculation_allowed": not skipped,
        "expected_sequence_bar_count": MODEL_B_SEQUENCE_BARS,
        "coverage_denominator": 300,
        "skipped_missing_data": skipped,
    }


def aggregate_day_frame(frame: pd.DataFrame, *, day: pd.Timestamp, universe: Sequence[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    normalized = normalize_qlib_1m_frame(frame)
    day = pd.Timestamp(day).normalize()
    normalized_universe = [normalize_instrument(value) for value in universe]
    universe_set = set(normalized_universe)
    if len(normalized_universe) != len(universe_set):
        raise ProviderBuildError(f"{STOP_SEMANTICS}: requested universe contains duplicate instruments")

    input_dates = normalized["datetime"].dt.normalize()
    if input_dates.isna().any():
        raise ProviderBuildError(f"{STOP_NO_1M}: normalized input contains unparseable/NaT datetime")
    out_of_scope_dates = sorted(
        str(pd.Timestamp(value).date())
        for value in pd.Index(input_dates.unique())
        if pd.Timestamp(value).normalize() != day
    )
    if out_of_scope_dates:
        raise ProviderBuildError(
            f"{STOP_SEMANTICS}: OUT_OF_SCOPE_DATE requested={day.date()} observed={out_of_scope_dates}"
        )

    observed_instruments = set(normalized["instrument"].astype(str).tolist())
    out_of_scope_instruments = sorted(observed_instruments.difference(universe_set))
    if out_of_scope_instruments:
        raise ProviderBuildError(
            f"{STOP_SEMANTICS}: OUT_OF_SCOPE_INSTRUMENT observed={out_of_scope_instruments}"
        )

    output: list[pd.DataFrame] = []
    audits: list[dict[str, Any]] = []
    for instrument in normalized_universe:
        bars, audit = aggregate_instrument_day(normalized, day=day, instrument=instrument)
        audits.append(audit)
        if not bars.empty:
            output.append(bars)
    bars_out = pd.concat(output, ignore_index=True) if output else pd.DataFrame(columns=["date", "instrument", "datetime", *FIELDS, "bar_status"])
    audit_out = pd.DataFrame(audits)
    return bars_out, audit_out


def read_csi300_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise ProviderBuildError(f"{STOP_PREFIX}: missing instruments/csi300.txt at {path}")
    records: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.replace("\t", " ").split()
        instrument = normalize_instrument(parts[0])
        record: dict[str, Any] = {"instrument": instrument, "raw_line": raw_line}
        if len(parts) >= 3:
            record["effective_start"] = parts[1]
            record["effective_end"] = parts[2]
        records.append(record)
    instruments = [record["instrument"] for record in records]
    if len(records) != 300 or len(set(instruments)) != 300:
        raise ProviderBuildError(f"{STOP_QUALITY}: csi300 denominator must remain exactly 300; rows={len(records)} unique={len(set(instruments))}")
    if any(item.startswith("BJ") for item in instruments):
        raise ProviderBuildError(f"{STOP_QUALITY}: csi300 contains BJ instrument")
    return records


def tree_structure_manifest(root: Path) -> tuple[list[dict[str, Any]], str]:
    if not root.exists() or not root.is_dir():
        raise ProviderBuildError(f"{STOP_PREFIX}: source Provider not found: {root}")
    rows: list[dict[str, Any]] = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        stat = path.stat()
        rows.append({"path": path.relative_to(root).as_posix(), "size": int(stat.st_size)})
    if not rows:
        raise ProviderBuildError(f"{STOP_PREFIX}: source Provider tree is empty")
    return rows, sha256_json(rows)


def development_source_tree_hash(*, structure_sha256: str, source_day_hashes: Mapping[str, str], csi300_sha256: str, dev_calendar_sha256: str) -> str:
    return sha256_json({
        "structure_sha256": structure_sha256,
        "source_day_hashes": dict(sorted(source_day_hashes.items())),
        "csi300_sha256": csi300_sha256,
        "development_calendar_sha256": dev_calendar_sha256,
        "hard_end": str(DEVELOPMENT_HARD_END.date()),
        "test_feature_values_read": False,
    })


def quality_report_from_parts(*, day_audits: Sequence[pd.DataFrame], daily_parts: Sequence[pd.DataFrame], expected_denominator: int = 300, sample_scope: bool = False) -> dict[str, Any]:
    coverage: dict[str, Any] = {}
    missing_records: list[dict[str, Any]] = []
    nan_count = 0
    inf_count = 0
    duplicate_count = 0
    cutoff_violations = 0
    for bars, audit in zip(daily_parts, day_audits):
        if audit.empty:
            continue
        day = str(audit.iloc[0]["date"])
        valid = audit.loc[audit["status"].eq("VALID")]
        coverage[day] = {
            "valid_instrument_count": int(len(valid)),
            "expected_static_csi300": int(expected_denominator),
            "ratio": float(len(valid) / expected_denominator),
        }
        for row in audit.loc[~audit["status"].eq("VALID")].to_dict("records"):
            missing_records.append({
                "date": day,
                "instrument": row["instrument"],
                "status": "skipped_missing_data",
                "missing_type": row.get("missing_type") or row.get("reason", ""),
                "reason": row.get("reason", ""),
                "raw_row_count": int(row.get("raw_row_count", 0) or 0),
                "actual_bar_count": int(row.get("actual_bar_count", row.get("real_bar_count", 0)) or 0),
                "last_timestamp": row.get("last_timestamp") or row.get("source_end"),
                "duplicate_count": int(row.get("duplicate_count", 0) or 0),
                "duplicate_timestamps": list(row.get("duplicate_timestamps", []) or []),
                "unexpected_minute_count": int(row.get("unexpected_minute_count", 0) or 0),
                "unexpected_minute_timestamps": list(row.get("unexpected_minute_timestamps", []) or []),
            })
        if not bars.empty:
            numeric = bars.loc[:, list(FIELDS)].to_numpy(dtype=float)
            nan_count += int(np.isnan(numeric).sum())
            inf_count += int(np.isinf(numeric).sum())
            duplicate_count += int(bars.duplicated(["instrument", "datetime"], keep=False).sum())
            cutoff_violations += int((pd.to_datetime(bars["datetime"]) > pd.Timestamp(f"{day} 14:45:00")).sum())
    coverage_blocked = (not sample_scope) and any(item["valid_instrument_count"] < expected_denominator for item in coverage.values())
    status = "SAMPLE_AUDIT_ONLY" if sample_scope else ("PASS" if not coverage_blocked and nan_count == 0 and inf_count == 0 and duplicate_count == 0 and cutoff_violations == 0 else "BLOCKED")
    return {
        "status": status,
        "sample_scope": bool(sample_scope),
        "coverage_by_day": coverage,
        "coverage_missing_count": len(missing_records),
        "coverage_missing_records": missing_records,
        "coverage_gate": {"status": "BLOCKED" if coverage_blocked else ("NOT_APPLICABLE_SAMPLE" if sample_scope else "PASS"), "expected_static_csi300": expected_denominator, "denominator_relaxed": False},
        "nan_gate": {"status": "BLOCKED" if nan_count else "PASS", "nan_count": nan_count, "relaxed": False},
        "inf_count": inf_count,
        "duplicate_key_count": duplicate_count,
        "cutoff_violation_count": cutoff_violations,
        "bars_per_day": 15,
        "general_provider_1500_fix_is_separate": True,
    }


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))



def qlib_runtime_fingerprint() -> dict[str, Any]:
    try:
        import qlib
    except Exception as exc:  # pragma: no cover
        raise ProviderBuildError(f"{STOP_PREFIX}: qlib import failed: {exc}") from exc
    module_file = Path(getattr(qlib, "__file__", "")).resolve()
    return {
        "qlib_version": str(getattr(qlib, "__version__", "UNKNOWN")),
        "qlib_module_file": str(module_file),
        "qlib_module_sha256": sha256_file(module_file) if module_file.is_file() else None,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
    }

def _identity_payload(
    *,
    builder_sha256: str,
    config_sha256: str,
    contract_sha256: str,
    source_structure_sha256: str,
    runtime_fingerprint: Mapping[str, Any],
    scope_start: pd.Timestamp,
    scope_end: pd.Timestamp,
    development_calendar_sha256: str,
    universe: Sequence[str],
    full_universe: bool,
    audit_only: bool,
    csi300_sha256: str,
) -> dict[str, Any]:
    normalized_universe = [normalize_instrument(item) for item in universe]
    scope_identity = {
        "start": str(pd.Timestamp(scope_start).date()),
        "end": str(pd.Timestamp(scope_end).date()),
        "development_calendar_sha256": development_calendar_sha256,
        "universe_scope": "FULL_CSI300" if full_universe else "SAMPLE",
        "universe_count": len(normalized_universe),
        "universe_sha256": sha256_json(normalized_universe),
        "audit_only": bool(audit_only),
        "source_csi300_sha256": csi300_sha256,
    }
    return {
        "builder_sha256": builder_sha256,
        "config_sha256": config_sha256,
        "contract_sha256": contract_sha256,
        "source_tree_structure_sha256": source_structure_sha256,
        "development_hard_end": str(DEVELOPMENT_HARD_END.date()),
        "runtime_fingerprint": dict(runtime_fingerprint),
        "scope": scope_identity,
    }


def _validate_existing_staging(staging_dir: Path, identity: Mapping[str, Any]) -> dict[str, Any] | None:
    manifest_path = staging_dir / "staging_manifest.json"
    if not staging_dir.exists():
        return None
    if not manifest_path.exists():
        if any(staging_dir.iterdir()):
            raise ProviderBuildError(f"{STOP_CONTENT}: nonempty staging exists without manifest: {staging_dir}")
        return None
    manifest = _load_json(manifest_path)
    if manifest.get("identity") != dict(identity):
        raise ProviderBuildError(f"{STOP_CONTENT}: staging identity mismatch")
    return manifest


def _day_part_paths(staging_dir: Path, day: pd.Timestamp) -> tuple[Path, Path]:
    key = pd.Timestamp(day).strftime("%Y-%m-%d")
    return staging_dir / "daily" / f"{key}.csv", staging_dir / "daily_audit" / f"{key}.json"


def _verify_existing_day_part(staging_dir: Path, day: pd.Timestamp, manifest: Mapping[str, Any], source_hash: str) -> bool:
    key = pd.Timestamp(day).strftime("%Y-%m-%d")
    entry = manifest.get("days", {}).get(key)
    if entry is None:
        return False
    csv_path, audit_path = _day_part_paths(staging_dir, day)
    if not csv_path.exists() or not audit_path.exists():
        raise ProviderBuildError(f"{STOP_CONTENT}: resume day files missing for {key}")
    if sha256_file(csv_path) != entry.get("bars_sha256") or sha256_file(audit_path) != entry.get("audit_sha256"):
        raise ProviderBuildError(f"{STOP_CONTENT}: resume day output hash mismatch for {key}")
    if entry.get("source_day_sha256") != source_hash:
        raise ProviderBuildError(f"{STOP_CONTENT}: resume source day hash mismatch for {key}")
    return True


def _assert_exact_daily_file_sets(staging_dir: Path, day_keys: Sequence[str]) -> None:
    expected_csv = {f"{key}.csv" for key in day_keys}
    expected_audit = {f"{key}.json" for key in day_keys}
    actual_csv = {path.relative_to(staging_dir / "daily").as_posix() for path in (staging_dir / "daily").rglob("*") if path.is_file()} if (staging_dir / "daily").exists() else set()
    actual_audit = {path.relative_to(staging_dir / "daily_audit").as_posix() for path in (staging_dir / "daily_audit").rglob("*") if path.is_file()} if (staging_dir / "daily_audit").exists() else set()
    if actual_csv != expected_csv or actual_audit != expected_audit:
        raise ProviderBuildError(
            f"{STOP_CONTENT}: daily file set mismatch "
            f"missing_csv={sorted(expected_csv-actual_csv)} extra_csv={sorted(actual_csv-expected_csv)} "
            f"missing_audit={sorted(expected_audit-actual_audit)} extra_audit={sorted(actual_audit-expected_audit)}"
        )


def _staging_content_manifest(staging_dir: Path, day_keys: Sequence[str]) -> tuple[list[dict[str, Any]], str]:
    relative_paths = [
        "source_tree_structure_manifest.json",
        "instruments/csi300.txt",
        "calendars/15min_expected.txt",
        "quality_report.json",
        "coverage_missing_by_day.json",
    ]
    relative_paths.extend(f"daily/{key}.csv" for key in day_keys)
    relative_paths.extend(f"daily_audit/{key}.json" for key in day_keys)
    rows: list[dict[str, Any]] = []
    for rel in sorted(relative_paths):
        path = staging_dir / rel
        if not path.exists() or not path.is_file():
            raise ProviderBuildError(f"{STOP_CONTENT}: staging content file missing: {rel}")
        rows.append({"path": rel, "size": int(path.stat().st_size), "sha256": sha256_file(path)})
    return rows, sha256_json(rows)


def qlib_day_reader(provider_uri: Path) -> Callable[[pd.Timestamp, Sequence[str]], pd.DataFrame]:
    try:
        import qlib
        from qlib.constant import REG_CN
        from qlib.data import D
    except Exception as exc:  # pragma: no cover - local Qlib only
        raise ProviderBuildError(f"{STOP_PREFIX}: qlib import failed: {exc}") from exc
    qlib.init(provider_uri=str(provider_uri), region=REG_CN)

    def read(day: pd.Timestamp, instruments: Sequence[str]) -> pd.DataFrame:
        day = pd.Timestamp(day).normalize()
        if day > DEVELOPMENT_HARD_END:
            raise ProviderBuildError(f"{STOP_TEST}: attempted 1m read on {day.date()}")
        frame = D.features(
            list(instruments),
            [f"${field}" for field in FIELDS],
            start_time=f"{day.date()} 09:31:00",
            end_time=f"{day.date()} 14:45:00",
            freq="1min",
        )
        return normalize_qlib_1m_frame(frame)

    return read


def qlib_development_calendar(provider_uri: Path, *, start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    try:
        import qlib
        from qlib.constant import REG_CN
        from qlib.data import D
    except Exception as exc:  # pragma: no cover
        raise ProviderBuildError(f"{STOP_PREFIX}: qlib import failed: {exc}") from exc
    if pd.Timestamp(end).normalize() > DEVELOPMENT_HARD_END:
        raise ProviderBuildError(f"{STOP_TEST}: calendar end exceeds development hard end")
    qlib.init(provider_uri=str(provider_uri), region=REG_CN)
    calendar = pd.DatetimeIndex(D.calendar(start_time=str(pd.Timestamp(start).date()), end_time=str(pd.Timestamp(end).date()), freq="day"))
    if calendar.empty:
        raise ProviderBuildError(f"{STOP_NO_1M}: development calendar empty")
    return calendar.normalize()


def build_staging(
    *,
    source_provider: Path,
    staging_base: Path,
    config_path: Path,
    contract_path: Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
    day_reader: Callable[[pd.Timestamp, Sequence[str]], pd.DataFrame] | None = None,
    calendar: Sequence[pd.Timestamp] | None = None,
    sample_instruments: Sequence[str] | None = None,
    audit_only: bool = False,
    finalize_only: bool = False,
) -> Path:
    start = pd.Timestamp(start).normalize()
    end = pd.Timestamp(end).normalize()
    if start > end:
        raise ProviderBuildError(f"{STOP_PREFIX}: start exceeds end")
    if end > DEVELOPMENT_HARD_END:
        raise ProviderBuildError(f"{STOP_TEST}: end={end.date()} exceeds {DEVELOPMENT_HARD_END.date()}")

    config = _load_json(config_path)
    contract = _load_json(contract_path)
    model_contract = validate_experiment_contract(contract)
    if config.get("legacy_windows") != [list(item) for item in LEGACY_WINDOWS]:
        raise ProviderBuildError(f"{STOP_SEMANTICS}: config legacy windows differ from frozen code")
    if config.get("bars_per_day") != MODEL_B_BARS_PER_DAY or config.get("decision_time") != "14:45:00":
        raise ProviderBuildError(f"{STOP_SEMANTICS}: config Model B bar/cutoff contract changed")
    if config.get("runtime_model_b_reads_1m") is not False:
        raise ProviderBuildError(f"{STOP_SEMANTICS}: runtime Model B must not read 1m")
    if config.get("missing_data_policy") != STRICT_MISSING_DATA_POLICY:
        raise ProviderBuildError(f"{STOP_SEMANTICS}: strict missing-data skip policy changed")
    if config.get("fill_policy") != "no fill; any incomplete instrument/date is skipped before feature calculation":
        raise ProviderBuildError(f"{STOP_SEMANTICS}: fill policy must remain disabled")

    csi300_path = source_provider / "instruments" / "csi300.txt"
    records = read_csi300_records(csi300_path)
    full_universe = [item["instrument"] for item in records]
    universe = [normalize_instrument(item) for item in sample_instruments] if sample_instruments else full_universe
    if sample_instruments and not set(universe).issubset(set(full_universe)):
        raise ProviderBuildError(f"{STOP_QUALITY}: sample instrument outside csi300")
    csi300_sha = sha256_file(csi300_path)

    if calendar is None:
        calendar = qlib_development_calendar(source_provider, start=start, end=end)
    days = [pd.Timestamp(item).normalize() for item in calendar if start <= pd.Timestamp(item).normalize() <= end]
    if not days:
        raise ProviderBuildError(f"{STOP_NO_1M}: no trading days in requested range")
    if len(set(days)) != len(days):
        raise ProviderBuildError(f"{STOP_CONTENT}: duplicate trading days in development calendar")
    if max(days) > DEVELOPMENT_HARD_END:
        raise ProviderBuildError(f"{STOP_TEST}: requested trading calendar crosses Test")
    dev_calendar_sha = sha256_json([str(item.date()) for item in days])
    day_keys = [str(item.date()) for item in days]

    structure_rows, structure_sha = tree_structure_manifest(source_provider)
    builder_sha = sha256_file(Path(__file__).resolve())
    config_sha = sha256_file(config_path)
    contract_sha = sha256_file(contract_path)
    runtime = (
        {"mode": "injected_reader", "pandas_version": pd.__version__, "numpy_version": np.__version__}
        if day_reader is not None
        else qlib_runtime_fingerprint()
    )
    identity = _identity_payload(
        builder_sha256=builder_sha,
        config_sha256=config_sha,
        contract_sha256=contract_sha,
        source_structure_sha256=structure_sha,
        runtime_fingerprint=runtime,
        scope_start=start,
        scope_end=end,
        development_calendar_sha256=dev_calendar_sha,
        universe=universe,
        full_universe=not bool(sample_instruments),
        audit_only=bool(audit_only),
        csi300_sha256=csi300_sha,
    )
    staging_key = sha256_json(identity)[:20]
    staging_dir = staging_base / f"model_b_15m_1445_{staging_key}"
    existing = _validate_existing_staging(staging_dir, identity)
    if existing is None:
        if finalize_only:
            raise ProviderBuildError(f"{STOP_CONTENT}: finalize-only requires an existing staging with identical scope")
        run_mode = "FRESH"
        staging_dir.mkdir(parents=True, exist_ok=False)
        atomic_write_json(
            staging_dir / "source_tree_structure_manifest.json",
            {"files": structure_rows, "sha256": structure_sha, "content_bytes_read": False},
        )
        atomic_copy_bytes(
            csi300_path,
            staging_dir / "instruments" / "csi300.txt",
            expected_sha256=csi300_sha,
        )
        existing = {
            "schema_version": 2,
            "status": "IN_PROGRESS",
            "identity": identity,
            "days": {},
            "sample_scope": bool(sample_instruments),
            "audit_only": bool(audit_only),
            "scope_start": str(start.date()),
            "scope_end": str(end.date()),
            "development_calendar_sha256": dev_calendar_sha,
            "scope_id": sha256_json(identity["scope"]),
        }
        atomic_write_json(staging_dir / "staging_manifest.json", existing)
    else:
        run_mode = "FINALIZE_ONLY" if finalize_only else "RESUME"

    manifest = _load_json(staging_dir / "staging_manifest.json")
    if manifest.get("identity") != identity:
        raise ProviderBuildError(f"{STOP_CONTENT}: scope drift detected before resume/finalize")
    staged_csi300 = staging_dir / "instruments" / "csi300.txt"
    if not staged_csi300.exists() or sha256_file(staged_csi300) != csi300_sha:
        raise ProviderBuildError(f"{STOP_CONTENT}: staged csi300 content hash mismatch")

    source_day_hashes: dict[str, str] = {}
    daily_parts: list[pd.DataFrame] = []
    day_audits: list[pd.DataFrame] = []
    started = time.perf_counter()
    if not finalize_only:
        day_reader = day_reader or qlib_day_reader(source_provider)

    for day in days:
        key = str(day.date())
        if finalize_only:
            entry = manifest.get("days", {}).get(key)
            if entry is None:
                raise ProviderBuildError(f"{STOP_CONTENT}: finalize-only missing completed day {key}")
            source_hash = str(entry.get("source_day_sha256") or "")
            if len(source_hash) != 64:
                raise ProviderBuildError(f"{STOP_CONTENT}: finalize-only invalid source hash for {key}")
            csv_path, audit_path = _day_part_paths(staging_dir, day)
            if not csv_path.exists() or not audit_path.exists():
                raise ProviderBuildError(f"{STOP_CONTENT}: finalize-only day files missing for {key}")
            if sha256_file(csv_path) != entry.get("bars_sha256") or sha256_file(audit_path) != entry.get("audit_sha256"):
                raise ProviderBuildError(f"{STOP_CONTENT}: finalize-only day output hash mismatch for {key}")
            bars = pd.read_csv(csv_path, parse_dates=["datetime"])
            audit = pd.DataFrame(json.loads(audit_path.read_text(encoding="utf-8")))
            source_day_hashes[key] = source_hash
            daily_parts.append(bars)
            day_audits.append(audit)
            continue

        assert day_reader is not None
        source = day_reader(day, universe)
        if source.empty:
            raise ProviderBuildError(f"{STOP_NO_1M}: {key} has no 1m rows")
        source_hash = canonical_source_day_hash(source)
        source_day_hashes[key] = source_hash
        if _verify_existing_day_part(staging_dir, day, manifest, source_hash):
            csv_path, audit_path = _day_part_paths(staging_dir, day)
            bars = pd.read_csv(csv_path, parse_dates=["datetime"])
            audit = pd.DataFrame(json.loads(audit_path.read_text(encoding="utf-8")))
            daily_parts.append(bars)
            day_audits.append(audit)
            continue

        bars, audit = aggregate_day_frame(source, day=day, universe=universe)
        csv_path, audit_path = _day_part_paths(staging_dir, day)
        atomic_write_csv(csv_path, bars)
        atomic_write_json(audit_path, audit.to_dict("records"))
        entry = {
            "source_day_sha256": source_hash,
            "bars_sha256": sha256_file(csv_path),
            "audit_sha256": sha256_file(audit_path),
            "bars_rows": int(len(bars)),
            "valid_instruments": int(audit["status"].eq("VALID").sum()),
            "raw_rows": int(len(source)),
            "source_timestamp_min": None if source.empty else pd.Timestamp(source["datetime"].min()).isoformat(),
            "source_timestamp_max": None if source.empty else pd.Timestamp(source["datetime"].max()).isoformat(),
        }
        manifest.setdefault("days", {})[key] = entry
        manifest["last_completed_day"] = key
        manifest["last_run_mode"] = run_mode
        atomic_write_json(staging_dir / "staging_manifest.json", manifest)
        daily_parts.append(bars)
        day_audits.append(audit)

    if set(manifest.get("days", {})) != set(day_keys):
        raise ProviderBuildError(
            f"{STOP_CONTENT}: completed day set differs from bound scope "
            f"expected={day_keys} actual={sorted(manifest.get('days', {}))}"
        )
    _assert_exact_daily_file_sets(staging_dir, day_keys)

    expected_calendar_lines = [
        f"{day.date()} {bar_end}:00"
        for day in days
        for _, _, bar_end in LEGACY_WINDOWS
    ]
    expected_calendar_path = staging_dir / "calendars" / "15min_expected.txt"
    expected_calendar_path.parent.mkdir(parents=True, exist_ok=True)
    expected_calendar_path.write_text("\n".join(expected_calendar_lines) + "\n", encoding="utf-8")

    quality = quality_report_from_parts(
        day_audits=day_audits,
        daily_parts=daily_parts,
        expected_denominator=300,
        # audit_only controls side effects, not universe semantics.  A real
        # FULL_CSI300 audit must still enforce the frozen 300-name denominator.
        sample_scope=bool(sample_instruments),
    )
    atomic_write_json(staging_dir / "quality_report.json", quality)
    atomic_write_json(staging_dir / "coverage_missing_by_day.json", quality.get("coverage_missing_records", []))

    source_tree_sha = development_source_tree_hash(
        structure_sha256=structure_sha,
        source_day_hashes=source_day_hashes,
        csi300_sha256=csi300_sha,
        dev_calendar_sha256=dev_calendar_sha,
    )
    final_identity = {
        **identity,
        "source_1m_tree_sha256": source_tree_sha,
        "source_1m_development_content_sha256": sha256_json(source_day_hashes),
        "source_csi300_sha256": csi300_sha,
        "development_calendar_sha256": dev_calendar_sha,
        "model_contract": model_contract,
    }

    staging_rows, staging_aggregate_sha = _staging_content_manifest(staging_dir, day_keys)
    quality_sha = sha256_file(staging_dir / "quality_report.json")
    coverage_sha = sha256_file(staging_dir / "coverage_missing_by_day.json")
    calendar_sha = sha256_file(expected_calendar_path)
    staging_csi300_sha = sha256_file(staged_csi300)
    final_build_id = sha256_json({
        "final_identity": final_identity,
        "staging_aggregate_sha256": staging_aggregate_sha,
        "quality_report_sha256": quality_sha,
        "coverage_missing_sha256": coverage_sha,
        "expected_calendar_sha256": calendar_sha,
        "staging_csi300_sha256": staging_csi300_sha,
    })
    if sample_instruments:
        final_status = "AUDIT_ONLY_COMPLETE"
    elif quality["status"] != "PASS":
        final_status = "QUALITY_BLOCKED"
    elif audit_only:
        final_status = "AUDIT_ONLY_COMPLETE"
    else:
        final_status = "STAGING_COMPLETE"

    final_manifest = {
        **manifest,
        "schema_version": 2,
        "status": final_status,
        "identity": identity,
        "final_identity": final_identity,
        "build_id": final_build_id,
        "last_run_mode": run_mode,
        "scope_start": str(start.date()),
        "scope_end": str(end.date()),
        "scope_id": sha256_json(identity["scope"]),
        "scope_day_count": len(days),
        "sample_scope": bool(sample_instruments),
        "audit_only": bool(audit_only),
        "universe_scope": "SAMPLE" if sample_instruments else "FULL_CSI300",
        "universe_count": len(universe),
        "universe_sha256": sha256_json(universe),
        "source_1m_tree_sha256": source_tree_sha,
        "source_1m_tree_hash_scope": "tree structure metadata + csi300 + requested Train/Valid day content hashes; no Test feature values read",
        "source_day_hashes": source_day_hashes,
        "legacy_windows": legacy_window_payload(),
        "decision_time": "14:45:00",
        "bars_per_day": MODEL_B_BARS_PER_DAY,
        "model_contract": model_contract,
        "expected_static_csi300": 300,
        "coverage_denominator_relaxed": False,
        "nan_gate_relaxed": False,
        "missing_data_policy": STRICT_MISSING_DATA_POLICY,
        "feature_calculation_requires_three_complete_real_15m_days": True,
        "synthetic_missing_data_rows_allowed": False,
        "daily_frequency_substitution_allowed": False,
        "test_feature_values_read": False,
        "general_provider_1500_fix_is_separate": True,
        "staging_content_files": staging_rows,
        "staging_aggregate_sha256": staging_aggregate_sha,
        "quality_report_sha256": quality_sha,
        "coverage_missing_sha256": coverage_sha,
        "expected_calendar_sha256": calendar_sha,
        "staging_csi300_sha256": staging_csi300_sha,
        "resume_semantics": {
            "FRESH": "create new content-addressed staging for this exact scope only",
            "RESUME": "same scope identity; reread completed 1m days and require source/output hashes unchanged",
            "FINALIZE_ONLY": "same scope identity; no 1m reads; require every bound day already committed and hash-valid",
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    atomic_write_json(staging_dir / "staging_manifest.json", final_manifest)
    atomic_write_json(staging_dir / "provider_manifest.json", final_manifest)
    return staging_dir

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build isolated Model-B 14:45 15m CSV staging from frozen Qlib 1m Provider.")
    parser.add_argument("--source-provider", required=True)
    parser.add_argument("--staging-base", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--experiment-contract", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--sample-instruments", default="")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--finalize-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sample = [item.strip().upper() for item in args.sample_instruments.split(",") if item.strip()]
    try:
        output = build_staging(
            source_provider=Path(args.source_provider),
            staging_base=Path(args.staging_base),
            config_path=Path(args.config),
            contract_path=Path(args.experiment_contract),
            start=pd.Timestamp(args.start),
            end=pd.Timestamp(args.end),
            sample_instruments=sample or None,
            audit_only=bool(args.audit_only),
            finalize_only=bool(args.finalize_only),
        )
    except ProviderBuildError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
