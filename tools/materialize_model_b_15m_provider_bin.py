from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

FIELDS: tuple[str, ...] = ("open", "high", "low", "close", "volume", "amount")
BAR_LABELS = [
    "09:45", "10:00", "10:15", "10:30", "10:45", "11:00", "11:15", "11:30",
    "13:15", "13:30", "13:45", "14:00", "14:15", "14:30", "14:45",
]
STOP = "STOP_QLIB_BIN_MATERIALIZE"
STOP_ROUNDTRIP = "STOP_QLIB_BIN_ROUNDTRIP_MISMATCH"
STOP_STAGING = "STOP_STAGING_SNAPSHOT_MISMATCH"
DEVELOPMENT_HARD_END = pd.Timestamp("2022-12-30")
EXPECTED_LABEL_DEFINITION = "label = close(T+1) / close(T) - 1；标签不得进入T日14:45输入"
EXPECTED_WINDOW_CONTRACT = "T-2、T-1、T各15根15分钟Bar，共45根；序列270维 + RAW31 = 301维"
EXPECTED_SPLITS = {
    "train": "2016-01-04 ~ 2022-06-30",
    "purge_1": "2022-07-01 ~ 2022-07-04",
    "valid": "2022-07-05 ~ 2022-12-30",
    "purge_2": "2023-01-03 ~ 2023-01-04",
    "test": "2023-01-05 ~ 2026-01-05",
}
EXPECTED_MODEL_CONTRACT = {
    "bars_per_day": 15,
    "sequence_bars": 45,
    "sequence_dims": 270,
    "raw31_dims": 31,
    "total_dims": 301,
    "label_horizon": "T+1",
    "label_is_model_input": False,
    "train_end": "2022-06-30",
    "valid_end": "2022-12-30",
    "test_start": "2023-01-05",
}


class MaterializeError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def tree_content_manifest(root: Path, *, exclude_names: Iterable[str] = ()) -> tuple[list[dict[str, Any]], str]:
    excluded = set(exclude_names)
    rows: list[dict[str, Any]] = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        if path.name in excluded:
            continue
        rows.append({"path": path.relative_to(root).as_posix(), "size": path.stat().st_size, "sha256": sha256_file(path)})
    return rows, sha256_json(rows)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise MaterializeError(f"{STOP_STAGING}: missing {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_experiment_contract(contract: Mapping[str, Any]) -> dict[str, Any]:
    if contract.get("feature_cutoff") != "T日 14:45:00 Asia/Shanghai；任何模型输入不得晚于此时点":
        raise MaterializeError(f"{STOP_STAGING}: experiment feature_cutoff changed")
    if contract.get("label_definition") != EXPECTED_LABEL_DEFINITION:
        raise MaterializeError(f"{STOP_STAGING}: T+1 label isolation contract changed")
    if contract.get("window") != EXPECTED_WINDOW_CONTRACT:
        raise MaterializeError(f"{STOP_STAGING}: 45-bar/270+31=301 window contract changed")
    splits = contract.get("splits") or {}
    for key, expected in EXPECTED_SPLITS.items():
        if splits.get(key) != expected:
            raise MaterializeError(f"{STOP_STAGING}: split {key} changed")
    return dict(EXPECTED_MODEL_CONTRACT)


def _canonical_instruments(values: Sequence[Any]) -> list[str]:
    result = [str(value).strip().upper() for value in values]
    if any(not value or value == "NAN" for value in result):
        raise MaterializeError(f"{STOP_STAGING}: invalid instrument value")
    return result


def _read_csi300(path: Path) -> list[str]:
    if not path.exists():
        raise MaterializeError(f"{STOP_STAGING}: missing csi300.txt")
    rows: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(line.replace("\t", " ").split()[0].upper())
    if len(rows) != 300 or len(set(rows)) != 300 or any(item.startswith("BJ") for item in rows):
        raise MaterializeError(f"{STOP_STAGING}: csi300 must be exactly 300 unique non-BJ instruments")
    return rows


def _expected_staging_content_paths(day_keys: Sequence[str]) -> list[str]:
    paths = [
        "source_tree_structure_manifest.json",
        "instruments/csi300.txt",
        "calendars/15min_expected.txt",
        "quality_report.json",
        "coverage_missing_by_day.json",
    ]
    paths.extend(f"daily/{day}.csv" for day in day_keys)
    paths.extend(f"daily_audit/{day}.json" for day in day_keys)
    return sorted(paths)


def _verify_daily_payload(staging_dir: Path, day: str, entry: Mapping[str, Any], *, require_full: bool) -> dict[str, Any]:
    day_ts = pd.Timestamp(day).normalize()
    if day_ts > DEVELOPMENT_HARD_END:
        raise MaterializeError(f"{STOP_STAGING}: staging day crosses Test boundary: {day}")
    bars_path = staging_dir / "daily" / f"{day}.csv"
    audit_path = staging_dir / "daily_audit" / f"{day}.json"
    if not bars_path.exists() or not audit_path.exists():
        raise MaterializeError(f"{STOP_STAGING}: missing daily payload for {day}")
    if sha256_file(bars_path) != entry.get("bars_sha256"):
        raise MaterializeError(f"{STOP_STAGING}: bars_sha256 mismatch for {day}")
    if sha256_file(audit_path) != entry.get("audit_sha256"):
        raise MaterializeError(f"{STOP_STAGING}: audit_sha256 mismatch for {day}")

    bars = pd.read_csv(bars_path, parse_dates=["datetime"])
    audit_rows = json.loads(audit_path.read_text(encoding="utf-8"))
    audit = pd.DataFrame(audit_rows)
    if int(entry.get("bars_rows", -1)) != len(bars):
        raise MaterializeError(f"{STOP_STAGING}: bars_rows mismatch for {day}")
    if bars.empty:
        raise MaterializeError(f"{STOP_STAGING}: empty full staging bars for {day}")
    required = {"instrument", "datetime", *FIELDS}
    if not required.issubset(bars.columns):
        raise MaterializeError(f"{STOP_STAGING}: malformed daily bars for {day}")
    if bars.duplicated(["instrument", "datetime"], keep=False).any():
        raise MaterializeError(f"{STOP_STAGING}: duplicate daily keys for {day}")
    numeric = bars.loc[:, list(FIELDS)].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise MaterializeError(f"{STOP_STAGING}: NaN/Inf in daily bars for {day}")
    if not pd.to_datetime(bars["datetime"]).dt.normalize().eq(day_ts).all():
        raise MaterializeError(f"{STOP_STAGING}: daily bars contain another trade date for {day}")
    if (pd.to_datetime(bars["datetime"]) > pd.Timestamp(f"{day} 14:45:00")).any():
        raise MaterializeError(f"{STOP_STAGING}: 14:45 cutoff violation for {day}")
    for instrument, group in bars.groupby("instrument", sort=False):
        labels = group.sort_values("datetime")["datetime"].dt.strftime("%H:%M").tolist()
        if labels != BAR_LABELS:
            raise MaterializeError(f"{STOP_STAGING}: {instrument} {day} is not exact 15-bar contract")
    if require_full:
        if audit.empty or len(audit) != 300:
            raise MaterializeError(f"{STOP_STAGING}: full daily audit must contain exactly 300 instruments for {day}")
        if not audit["status"].astype(str).eq("VALID").all():
            raise MaterializeError(f"{STOP_STAGING}: full staging contains rejected instrument/day for {day}")
        if bars["instrument"].astype(str).str.upper().nunique() != 300:
            raise MaterializeError(f"{STOP_STAGING}: full daily bars do not contain 300 instruments for {day}")
    return {"bars_rows": len(bars), "audit_rows": len(audit)}


def verify_staging_snapshot(staging_dir: Path, contract_path: Path) -> dict[str, Any]:
    manifest = _load_json(staging_dir / "staging_manifest.json")
    provider_manifest = _load_json(staging_dir / "provider_manifest.json")
    quality = _load_json(staging_dir / "quality_report.json")
    if manifest != provider_manifest:
        raise MaterializeError(f"{STOP_STAGING}: provider_manifest differs from staging_manifest")
    if manifest.get("schema_version") != 2:
        raise MaterializeError(f"{STOP_STAGING}: unsupported staging schema")
    if manifest.get("status") != "STAGING_COMPLETE" or quality.get("status") != "PASS":
        raise MaterializeError(
            f"{STOP}: staging is not publish-eligible; status={manifest.get('status')} quality={quality.get('status')}"
        )
    if manifest.get("sample_scope") is not False or manifest.get("audit_only") is not False:
        raise MaterializeError(f"{STOP_STAGING}: sample/audit-only staging cannot materialize")
    if manifest.get("universe_scope") != "FULL_CSI300" or manifest.get("universe_count") != 300:
        raise MaterializeError(f"{STOP_STAGING}: materialize requires full CSI300 scope")
    if manifest.get("test_feature_values_read") is not False:
        raise MaterializeError(f"{STOP_STAGING}: Test read flag must remain false")

    contract = _load_json(contract_path)
    model_contract = validate_experiment_contract(contract)
    if sha256_file(contract_path) != manifest.get("identity", {}).get("contract_sha256"):
        raise MaterializeError(f"{STOP_STAGING}: experiment contract hash differs from staging identity")
    if manifest.get("model_contract") != model_contract or manifest.get("final_identity", {}).get("model_contract") != model_contract:
        raise MaterializeError(f"{STOP_STAGING}: staged Model B contract differs from materialize contract")

    identity = manifest.get("identity") or {}
    final_identity = manifest.get("final_identity") or {}
    for key, value in identity.items():
        if final_identity.get(key) != value:
            raise MaterializeError(f"{STOP_STAGING}: final_identity does not preserve initial identity field {key}")
    scope = identity.get("scope") or {}
    if manifest.get("scope_id") != sha256_json(scope):
        raise MaterializeError(f"{STOP_STAGING}: scope_id mismatch")
    if scope.get("universe_scope") != "FULL_CSI300" or scope.get("universe_count") != 300 or scope.get("audit_only") is not False:
        raise MaterializeError(f"{STOP_STAGING}: identity scope is not full CSI300")
    start = pd.Timestamp(scope.get("start")).normalize()
    end = pd.Timestamp(scope.get("end")).normalize()
    if start > end or end > DEVELOPMENT_HARD_END:
        raise MaterializeError(f"{STOP_STAGING}: invalid or Test-crossing scope")
    if manifest.get("scope_start") != str(start.date()) or manifest.get("scope_end") != str(end.date()):
        raise MaterializeError(f"{STOP_STAGING}: manifest scope start/end mismatch")
    if manifest.get("development_calendar_sha256") not in {None, scope.get("development_calendar_sha256")}:
        raise MaterializeError(f"{STOP_STAGING}: development calendar identity mismatch")
    if manifest.get("final_identity", {}).get("development_calendar_sha256") != scope.get("development_calendar_sha256"):
        raise MaterializeError(f"{STOP_STAGING}: final development calendar identity mismatch")

    csi300_path = staging_dir / "instruments" / "csi300.txt"
    expected_universe = _read_csi300(csi300_path)
    csi_sha = sha256_file(csi300_path)
    if csi_sha != manifest.get("staging_csi300_sha256") or csi_sha != scope.get("source_csi300_sha256"):
        raise MaterializeError(f"{STOP_STAGING}: csi300.txt SHA mismatch")
    if sha256_json(expected_universe) != scope.get("universe_sha256") or sha256_json(expected_universe) != manifest.get("universe_sha256"):
        raise MaterializeError(f"{STOP_STAGING}: CSI300 universe identity mismatch")

    days = manifest.get("days") or {}
    day_keys = sorted(days)
    if not day_keys:
        raise MaterializeError(f"{STOP_STAGING}: no staged days")
    if any(pd.Timestamp(day).normalize() > DEVELOPMENT_HARD_END for day in day_keys):
        raise MaterializeError(f"{STOP_STAGING}: staged days cross Test boundary")
    if any(not (start <= pd.Timestamp(day).normalize() <= end) for day in day_keys):
        raise MaterializeError(f"{STOP_STAGING}: staged day outside scope")

    expected_csv = {f"{day}.csv" for day in day_keys}
    expected_audit = {f"{day}.json" for day in day_keys}
    actual_csv = {p.relative_to(staging_dir / "daily").as_posix() for p in (staging_dir / "daily").rglob("*") if p.is_file()}
    actual_audit = {p.relative_to(staging_dir / "daily_audit").as_posix() for p in (staging_dir / "daily_audit").rglob("*") if p.is_file()}
    if actual_csv != expected_csv or actual_audit != expected_audit:
        raise MaterializeError(
            f"{STOP_STAGING}: extra/missing daily files "
            f"missing_csv={sorted(expected_csv-actual_csv)} extra_csv={sorted(actual_csv-expected_csv)} "
            f"missing_audit={sorted(expected_audit-actual_audit)} extra_audit={sorted(actual_audit-expected_audit)}"
        )
    daily_audit: dict[str, Any] = {}
    for day in day_keys:
        daily_audit[day] = _verify_daily_payload(staging_dir, day, days[day], require_full=True)

    expected_calendar_path = staging_dir / "calendars" / "15min_expected.txt"
    if not expected_calendar_path.exists():
        raise MaterializeError(f"{STOP_STAGING}: missing expected 15m calendar")
    if sha256_file(expected_calendar_path) != manifest.get("expected_calendar_sha256"):
        raise MaterializeError(f"{STOP_STAGING}: expected calendar SHA mismatch")
    expected_calendar = pd.DatetimeIndex(
        pd.to_datetime([line.strip() for line in expected_calendar_path.read_text(encoding="utf-8").splitlines() if line.strip()], errors="raise")
    )
    if expected_calendar.empty or expected_calendar.max().normalize() > DEVELOPMENT_HARD_END:
        raise MaterializeError(f"{STOP_STAGING}: expected calendar is empty or crosses Test")
    if sorted(set(expected_calendar.strftime("%H:%M"))) != BAR_LABELS:
        raise MaterializeError(f"{STOP_STAGING}: expected calendar label set changed")
    if sorted(set(expected_calendar.normalize().strftime("%Y-%m-%d"))) != day_keys:
        raise MaterializeError(f"{STOP_STAGING}: expected calendar day set differs from staged days")
    dev_calendar_sha = sha256_json(day_keys)
    if dev_calendar_sha != scope.get("development_calendar_sha256"):
        raise MaterializeError(f"{STOP_STAGING}: development calendar SHA differs from bound scope")

    quality_path = staging_dir / "quality_report.json"
    coverage_path = staging_dir / "coverage_missing_by_day.json"
    if sha256_file(quality_path) != manifest.get("quality_report_sha256"):
        raise MaterializeError(f"{STOP_STAGING}: quality_report SHA mismatch")
    if sha256_file(coverage_path) != manifest.get("coverage_missing_sha256"):
        raise MaterializeError(f"{STOP_STAGING}: coverage_missing SHA mismatch")
    if quality.get("sample_scope") is not False:
        raise MaterializeError(f"{STOP_STAGING}: quality report is sample scope")
    if quality.get("coverage_gate", {}).get("expected_static_csi300") != 300 or quality.get("coverage_gate", {}).get("denominator_relaxed") is not False:
        raise MaterializeError(f"{STOP_STAGING}: 300-denominator coverage gate changed")
    if any(item.get("valid_instrument_count") != 300 for item in quality.get("coverage_by_day", {}).values()):
        raise MaterializeError(f"{STOP_STAGING}: coverage is below 300")
    if quality.get("nan_gate", {}).get("nan_count") != 0 or quality.get("nan_gate", {}).get("relaxed") is not False:
        raise MaterializeError(f"{STOP_STAGING}: NaN gate changed/failed")
    if int(quality.get("inf_count", 0)) != 0 or int(quality.get("duplicate_key_count", 0)) != 0 or int(quality.get("cutoff_violation_count", 0)) != 0:
        raise MaterializeError(f"{STOP_STAGING}: quality report contains inf/duplicate/cutoff failure")

    expected_paths = _expected_staging_content_paths(day_keys)
    actual_rows: list[dict[str, Any]] = []
    for rel in expected_paths:
        path = staging_dir / rel
        if not path.exists() or not path.is_file():
            raise MaterializeError(f"{STOP_STAGING}: missing staging content file {rel}")
        actual_rows.append({"path": rel, "size": int(path.stat().st_size), "sha256": sha256_file(path)})
    recorded_rows = manifest.get("staging_content_files")
    if actual_rows != recorded_rows:
        raise MaterializeError(f"{STOP_STAGING}: staging content file manifest mismatch")
    staging_aggregate_sha = sha256_json(actual_rows)
    if staging_aggregate_sha != manifest.get("staging_aggregate_sha256"):
        raise MaterializeError(f"{STOP_STAGING}: staging aggregate SHA mismatch")

    expected_build_id = sha256_json({
        "final_identity": final_identity,
        "staging_aggregate_sha256": staging_aggregate_sha,
        "quality_report_sha256": manifest.get("quality_report_sha256"),
        "coverage_missing_sha256": manifest.get("coverage_missing_sha256"),
        "expected_calendar_sha256": manifest.get("expected_calendar_sha256"),
        "staging_csi300_sha256": manifest.get("staging_csi300_sha256"),
    })
    if manifest.get("build_id") != expected_build_id:
        raise MaterializeError(f"{STOP_STAGING}: build_id does not bind verified staging snapshot")

    return {
        "manifest": manifest,
        "quality": quality,
        "expected_calendar": expected_calendar,
        "expected_universe": expected_universe,
        "scope_start": str(start.date()),
        "scope_end": str(end.date()),
        "staging_aggregate_sha256": staging_aggregate_sha,
        "daily_verified": daily_audit,
        "model_contract": model_contract,
    }


def _prepare_symbol_csvs(staging_dir: Path, output_dir: Path) -> tuple[pd.DatetimeIndex, list[str]]:
    daily = sorted((staging_dir / "daily").glob("*.csv"))
    if not daily:
        raise MaterializeError(f"{STOP}: staging daily CSVs are empty")
    output_dir.mkdir(parents=True, exist_ok=False)
    calendar: set[pd.Timestamp] = set()
    instruments: set[str] = set()
    for path in daily:
        frame = pd.read_csv(path, parse_dates=["datetime"])
        if frame.empty:
            continue
        required = {"instrument", "datetime", *FIELDS}
        if not required.issubset(frame.columns):
            raise MaterializeError(f"{STOP}: malformed staging part {path.name}")
        if frame.duplicated(["instrument", "datetime"]).any():
            raise MaterializeError(f"{STOP}: duplicate staging keys in {path.name}")
        numeric = frame.loc[:, list(FIELDS)].to_numpy(dtype=float)
        if not np.isfinite(numeric).all():
            raise MaterializeError(f"{STOP}: staging contains NaN/Inf in {path.name}")
        for instrument, group in frame.groupby("instrument", sort=True):
            instrument = str(instrument).upper()
            instruments.add(instrument)
            out = output_dir / f"{instrument}.csv"
            chunk = group.loc[:, ["datetime", *FIELDS]].copy().rename(columns={"datetime": "date"})
            mode = "a" if out.exists() else "w"
            chunk.to_csv(out, mode=mode, header=(mode == "w"), index=False, float_format="%.17g")
            calendar.update(pd.to_datetime(chunk["date"]).tolist())
    if not instruments or not calendar:
        raise MaterializeError(f"{STOP}: no materializable rows")
    expected_calendar_path = staging_dir / "calendars" / "15min_expected.txt"
    expected_calendar = pd.DatetimeIndex(pd.to_datetime([
        line.strip() for line in expected_calendar_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ], errors="raise"))
    return expected_calendar, sorted(instruments)


def _run_dump_bin(*, python_exe: str, dump_bin: Path, csv_dir: Path, provider_build_dir: Path) -> None:
    if not dump_bin.exists():
        raise MaterializeError(f"{STOP}: official dump_bin.py not found: {dump_bin}")
    cmd = [
        python_exe, str(dump_bin), "dump_all",
        "--csv_path", str(csv_dir),
        "--qlib_dir", str(provider_build_dir),
        "--freq", "15min",
        "--date_field_name", "date",
        "--include_fields", ",".join(FIELDS),
    ]
    completed = subprocess.run(cmd, text=True, capture_output=True)
    (provider_build_dir.parent / "dump_bin.stdout.log").write_text(completed.stdout or "", encoding="utf-8")
    (provider_build_dir.parent / "dump_bin.stderr.log").write_text(completed.stderr or "", encoding="utf-8")
    if completed.returncode != 0:
        raise MaterializeError(f"{STOP}: official dump_bin.py failed exit={completed.returncode}")


def _calendar_file(provider_dir: Path) -> Path:
    path = provider_dir / "calendars" / "15min.txt"
    if path.exists():
        return path
    raise MaterializeError(f"{STOP}: materialized Provider missing calendars/15min.txt")


def validate_calendar(provider_dir: Path, expected: pd.DatetimeIndex) -> None:
    path = _calendar_file(provider_dir)
    observed_index = pd.DatetimeIndex(pd.to_datetime([
        line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ], errors="raise"))
    expected = pd.DatetimeIndex(expected)
    if not observed_index.equals(expected):
        raise MaterializeError(
            f"{STOP_ROUNDTRIP}: calendar differs expected_count={len(expected)} observed_count={len(observed_index)}"
        )
    labels = sorted(set(observed_index.strftime("%H:%M")))
    if labels != BAR_LABELS:
        raise MaterializeError(f"{STOP_ROUNDTRIP}: 15m label set mismatch {labels}")


def float32_equal_frames(expected: pd.DataFrame, observed: pd.DataFrame) -> tuple[bool, dict[str, Any]]:
    keys = ["instrument", "datetime"]
    left = expected.loc[:, [*keys, *FIELDS]].copy()
    right = observed.loc[:, [*keys, *FIELDS]].copy()
    left["instrument"] = left["instrument"].astype(str).str.upper()
    right["instrument"] = right["instrument"].astype(str).str.upper()
    left["datetime"] = pd.to_datetime(left["datetime"])
    right["datetime"] = pd.to_datetime(right["datetime"])
    left = left.sort_values(keys, kind="mergesort").reset_index(drop=True)
    right = right.sort_values(keys, kind="mergesort").reset_index(drop=True)
    if left[keys].to_dict("records") != right[keys].to_dict("records"):
        return False, {"reason": "row_keys_mismatch", "expected_rows": len(left), "observed_rows": len(right)}
    mismatches: list[dict[str, Any]] = []
    for field in FIELDS:
        a = left[field].to_numpy(dtype=np.float32)
        b = right[field].to_numpy(dtype=np.float32)
        mask = ~(np.isfinite(a) & np.isfinite(b) & (a == b))
        for idx in np.flatnonzero(mask)[:20]:
            mismatches.append({"row": int(idx), "field": field, "expected": float(a[idx]), "observed": float(b[idx])})
    return (not mismatches), {"reason": "" if not mismatches else "float32_value_mismatch", "mismatches": mismatches}


def _validate_qlib_csi300_members(expected: Sequence[str], observed: Sequence[str]) -> dict[str, Any]:
    expected_list = _canonical_instruments(list(expected))
    observed_list = _canonical_instruments(list(observed))
    if len(observed_list) != 300 or len(set(observed_list)) != 300:
        raise MaterializeError(f"{STOP_ROUNDTRIP}: D.instruments('csi300') does not resolve to exactly 300 instruments")
    if set(observed_list) != set(expected_list):
        raise MaterializeError(f"{STOP_ROUNDTRIP}: materialized csi300 universe differs from staging/source CSI300")
    return {
        "status": "PASS",
        "resolved_count": len(observed_list),
        "resolved_sorted_sha256": sha256_json(sorted(observed_list)),
        "expected_sorted_sha256": sha256_json(sorted(expected_list)),
        "exact_set_equal": True,
    }


def _qlib_validate_csi300(provider_dir: Path, expected: Sequence[str], *, start: str, end: str) -> dict[str, Any]:
    try:
        import qlib
        from qlib.constant import REG_CN
        from qlib.data import D
    except Exception as exc:  # pragma: no cover
        raise MaterializeError(f"{STOP}: qlib import failed for csi300 validation: {exc}") from exc
    qlib.init(provider_uri=str(provider_dir), region=REG_CN)
    try:
        config = D.instruments("csi300")
    except Exception as exc:
        raise MaterializeError(f"{STOP_ROUNDTRIP}: D.instruments('csi300') is not readable: {exc}") from exc
    if config is None:
        raise MaterializeError(f"{STOP_ROUNDTRIP}: D.instruments('csi300') returned None")
    try:
        observed = D.list_instruments(config, start_time=start, end_time=end, freq="15min", as_list=True)
    except TypeError:
        observed = D.list_instruments(config, start_time=start, end_time=end, freq="15min")
    if isinstance(observed, Mapping):
        observed_values = list(observed.keys())
    else:
        observed_values = list(observed)
    audit = _validate_qlib_csi300_members(expected, observed_values)
    audit["d_instruments_readable"] = True
    return audit


def _qlib_roundtrip(provider_dir: Path, staging_dir: Path) -> None:
    try:
        import qlib
        from qlib.constant import REG_CN
        from qlib.data import D
    except Exception as exc:  # pragma: no cover
        raise MaterializeError(f"{STOP}: qlib import failed for roundtrip: {exc}") from exc
    qlib.init(provider_uri=str(provider_dir), region=REG_CN)
    for part in sorted((staging_dir / "daily").glob("*.csv")):
        expected = pd.read_csv(part, parse_dates=["datetime"])
        if expected.empty:
            continue
        day = pd.Timestamp(expected["datetime"].min()).normalize()
        day_instruments = sorted(expected["instrument"].astype(str).str.upper().unique())
        raw = D.features(
            day_instruments,
            [f"${field}" for field in FIELDS],
            start_time=f"{day.date()} 09:45:00",
            end_time=f"{day.date()} 14:45:00",
            freq="15min",
        )
        observed = raw.reset_index().rename(columns={f"${field}": field for field in FIELDS})
        observed.columns = [str(c).lower() for c in observed.columns]
        ok, evidence = float32_equal_frames(expected, observed)
        if not ok:
            raise MaterializeError(f"{STOP_ROUNDTRIP}: date={day.date()} evidence={evidence}")


def materialize(*, staging_dir: Path, work_root: Path, dump_bin: Path, python_exe: str, contract_path: Path) -> Path:
    # Critical boundary: verify the frozen staging snapshot before creating any dump_bin output.
    preflight = verify_staging_snapshot(staging_dir, contract_path)
    manifest = preflight["manifest"]
    build_id = str(manifest.get("build_id") or "")
    if len(build_id) != 64:
        raise MaterializeError(f"{STOP_STAGING}: invalid staging build_id")

    build_root = work_root / f"provider_build_{build_id[:20]}"
    csv_dir = build_root / "csv_by_instrument"
    provider_dir = build_root / "provider"
    if build_root.exists():
        marker = provider_dir / "model_b_provider_manifest.json"
        if marker.exists():
            prior = _load_json(marker)
            _, digest = tree_content_manifest(provider_dir, exclude_names={"model_b_provider_manifest.json"})
            if (
                prior.get("provider_tree_sha256") == digest
                and prior.get("source_staging_build_id") == build_id
                and prior.get("source_staging_aggregate_sha256") == preflight["staging_aggregate_sha256"]
            ):
                return provider_dir
        raise MaterializeError(f"{STOP}: existing materialize directory mismatches content address: {build_root}")

    build_root.mkdir(parents=True, exist_ok=False)
    expected_calendar, instruments = _prepare_symbol_csvs(staging_dir, csv_dir)
    if set(instruments) != set(preflight["expected_universe"]) or len(instruments) != 300:
        raise MaterializeError(f"{STOP_STAGING}: prepared symbol CSV universe differs from verified staging CSI300")
    provider_dir.mkdir(parents=True, exist_ok=False)
    _run_dump_bin(python_exe=python_exe, dump_bin=dump_bin, csv_dir=csv_dir, provider_build_dir=provider_dir)
    validate_calendar(provider_dir, expected_calendar)

    source_csi300 = staging_dir / "instruments" / "csi300.txt"
    dest_instruments = provider_dir / "instruments"
    dest_instruments.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_csi300, dest_instruments / "csi300.txt")
    if sha256_file(dest_instruments / "csi300.txt") != manifest.get("staging_csi300_sha256"):
        raise MaterializeError(f"{STOP_ROUNDTRIP}: copied csi300.txt SHA mismatch")

    universe_audit = _qlib_validate_csi300(
        provider_dir,
        preflight["expected_universe"],
        start=preflight["scope_start"],
        end=preflight["scope_end"],
    )
    _qlib_roundtrip(provider_dir, staging_dir)

    materialize_audit = {
        "schema_version": 1,
        "status": "PASS",
        "source_staging_build_id": build_id,
        "source_staging_aggregate_sha256": preflight["staging_aggregate_sha256"],
        "source_staging_scope": {"start": preflight["scope_start"], "end": preflight["scope_end"]},
        "model_contract": preflight["model_contract"],
        "staging_daily_verified": preflight["daily_verified"],
        "qlib_csi300_validation": universe_audit,
        "calendar_exact": True,
        "roundtrip_float32_equal": True,
        "test_feature_values_read": False,
    }
    (provider_dir / "model_b_materialize_audit.json").write_text(
        json.dumps(materialize_audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    tree_rows, tree_sha = tree_content_manifest(provider_dir, exclude_names={"model_b_provider_manifest.json"})
    marker = {
        "schema_version": 2,
        "artifact_type": "model_b_15m_1445_qlib_provider_candidate",
        "status": "PASS",
        "source_staging_build_id": build_id,
        "source_staging_aggregate_sha256": preflight["staging_aggregate_sha256"],
        "source_1m_tree_sha256": manifest.get("source_1m_tree_sha256"),
        "provider_tree_sha256": tree_sha,
        "provider_tree_files": tree_rows,
        "dump_bin_path": str(dump_bin),
        "dump_bin_sha256": sha256_file(dump_bin),
        "roundtrip_float32_equal": True,
        "calendar_exact": True,
        "qlib_csi300_exact_300": True,
        "runtime_reads_1m": False,
        "decision_time": "14:45:00",
        "bars_per_day": 15,
        "model_contract": preflight["model_contract"],
        "test_feature_values_read": False,
        "general_provider_1500_fix_is_separate": True,
    }
    (provider_dir / "model_b_provider_manifest.json").write_text(
        json.dumps(marker, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return provider_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Materialize a fully verified Model-B staging snapshot with official Qlib dump_bin into an isolated provider candidate directory."
    )
    parser.add_argument("--staging-dir", required=True)
    parser.add_argument("--work-root", required=True)
    parser.add_argument("--dump-bin", required=True)
    parser.add_argument("--experiment-contract", required=True)
    parser.add_argument("--python", default=sys.executable)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        result = materialize(
            staging_dir=Path(args.staging_dir),
            work_root=Path(args.work_root),
            dump_bin=Path(args.dump_bin),
            python_exe=args.python,
            contract_path=Path(args.experiment_contract),
        )
    except MaterializeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
