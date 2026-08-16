from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder = load_module("builder", "tools/build_model_b_15m_provider_staging.py")
materialize = load_module("materialize", "tools/materialize_model_b_15m_provider_bin.py")
publisher = load_module("publisher", "tools/publish_model_b_15m_provider.py")


def synthetic_1m(day: str, instruments=("SH600000", "SZ000001"), *, nan_at: tuple[str, str] | None = None) -> pd.DataFrame:
    day_ts = pd.Timestamp(day)
    times = builder.expected_minutes(day_ts)
    rows = []
    for inst_index, instrument in enumerate(instruments):
        for i, stamp in enumerate(times):
            value = 10.0 + inst_index + i / 1000.0
            row = {
                "instrument": instrument,
                "datetime": stamp,
                "open": value,
                "high": value + 0.01,
                "low": value - 0.01,
                "close": value + 0.001,
                "volume": 1000.0 + i,
                "amount": 10000.0 + i,
            }
            if nan_at and instrument == nan_at[0] and stamp.strftime("%H:%M") == nan_at[1]:
                row["close"] = np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def make_source_provider(tmp_path: Path) -> Path:
    provider = tmp_path / "cn_data_1min"
    (provider / "instruments").mkdir(parents=True)
    lines = []
    for i in range(300):
        if i < 150:
            code = f"SH{600000+i:06d}"
        else:
            code = f"SZ{1+i:06d}"
        lines.append(f"{code}\t2010-01-01\t2026-07-31")
    (provider / "instruments" / "csi300.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (provider / "calendars").mkdir()
    (provider / "calendars" / "1min.txt").write_text("synthetic\n", encoding="utf-8")
    (provider / "features").mkdir()
    (provider / "features" / "sentinel.bin").write_bytes(b"synthetic-provider-structure")
    return provider


def test_window_contract_is_exact_15_and_cutoff_safe() -> None:
    assert len(builder.LEGACY_WINDOWS) == 15
    assert [item[2] for item in builder.LEGACY_WINDOWS] == [
        "09:45", "10:00", "10:15", "10:30", "10:45", "11:00", "11:15", "11:30",
        "13:15", "13:30", "13:45", "14:00", "14:15", "14:30", "14:45",
    ]
    minutes = builder.expected_minutes(pd.Timestamp("2022-12-01"))
    assert len(minutes) == 225
    assert minutes.min() == pd.Timestamp("2022-12-01 09:31:00")
    assert minutes.max() == pd.Timestamp("2022-12-01 14:45:00")


def test_exact_15_real_bars_and_source_end_le_1445() -> None:
    day = pd.Timestamp("2022-12-01")
    raw = synthetic_1m(str(day.date()), instruments=("SH600000",))
    normalized = builder.normalize_qlib_1m_frame(raw)
    bars, audit = builder.aggregate_instrument_day(normalized, day=day, instrument="SH600000")
    assert len(bars) == 15
    assert bars["bar_status"].eq("REAL").all()
    assert bars["datetime"].max() == pd.Timestamp("2022-12-01 14:45:00")
    assert pd.Timestamp(audit["source_end"]) <= pd.Timestamp("2022-12-01 14:45:00")
    assert audit["real_bar_count"] == 15


def test_missing_nonfirst_whole_slot_is_skipped_without_fill() -> None:
    day = pd.Timestamp("2022-12-01")
    raw = synthetic_1m(str(day.date()), instruments=("SH600000",))
    missing = pd.date_range("2022-12-01 10:01", "2022-12-01 10:15", freq="1min")
    raw = raw.loc[~raw["datetime"].isin(missing)].copy()
    bars, audit = builder.aggregate_instrument_day(
        builder.normalize_qlib_1m_frame(raw), day=day, instrument="SH600000"
    )
    assert bars.empty
    assert audit["status"] == builder.SKIPPED_MISSING_DATA
    assert audit["disposition"] == "skipped_missing_data"
    assert audit["feature_calculation_allowed"] is False
    assert audit["missing_type"] == "MISSING_SLOT_10:15"
    assert audit["actual_bar_count"] == 14
    assert audit["filled_bar_count"] == 0
    assert audit["last_timestamp"] == pd.Timestamp("2022-12-01 14:45:00").isoformat()


def test_partial_or_nan_slot_is_rejected_not_silently_filled() -> None:
    day = pd.Timestamp("2022-12-01")
    raw = synthetic_1m(str(day.date()), instruments=("SH600000",))
    raw = raw.loc[raw["datetime"] != pd.Timestamp("2022-12-01 10:02")].copy()
    bars, audit = builder.aggregate_instrument_day(builder.normalize_qlib_1m_frame(raw), day=day, instrument="SH600000")
    assert bars.empty and audit["reason"].startswith("PARTIAL_SLOT_")

    raw_nan = synthetic_1m(str(day.date()), instruments=("SH600000",), nan_at=("SH600000", "10:02"))
    bars2, audit2 = builder.aggregate_instrument_day(builder.normalize_qlib_1m_frame(raw_nan), day=day, instrument="SH600000")
    assert bars2.empty and audit2["reason"].startswith("INVALID_OHLCVA_")


def test_no_1m_data_fails_closed() -> None:
    with pytest.raises(builder.ProviderBuildError, match=builder.STOP_NO_1M):
        builder.normalize_qlib_1m_frame(pd.DataFrame())


def test_300_denominator_and_nan_gate_are_not_relaxed() -> None:
    day = "2022-12-01"
    audits = pd.DataFrame([
        {"date": day, "instrument": f"SH{i:06d}", "status": "VALID" if i < 299 else "REJECTED", "reason": "NO_1M_DATA"}
        for i in range(300)
    ])
    bars = pd.DataFrame([{
        "date": day, "instrument": "SH000000", "datetime": pd.Timestamp(f"{day} 09:45"),
        "open": np.nan, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0, "amount": 1.0,
    }])
    report = builder.quality_report_from_parts(day_audits=[audits], daily_parts=[bars], expected_denominator=300, sample_scope=False)
    assert report["status"] == "BLOCKED"
    assert report["coverage_gate"]["status"] == "BLOCKED"
    assert report["coverage_gate"]["denominator_relaxed"] is False
    assert report["nan_gate"]["status"] == "BLOCKED"
    assert report["nan_gate"]["relaxed"] is False


def test_full_csi300_audit_only_still_enforces_300_coverage_gate(tmp_path: Path) -> None:
    provider = make_source_provider(tmp_path)
    records = builder.read_csi300_records(provider / "instruments" / "csi300.txt")
    universe = [row["instrument"] for row in records]
    day = pd.Timestamp("2022-12-01")
    # Deliberately omit exactly one CSI300 instrument.  audit_only must not
    # convert a real FULL_CSI300 scope into a sample/non-applicable gate.
    raw = synthetic_1m("2022-12-01", instruments=tuple(universe[:-1]))

    staging = builder.build_staging(
        source_provider=provider,
        staging_base=tmp_path / "staging",
        config_path=ROOT / "configs/model_b_15m_provider_1445.json",
        contract_path=ROOT / "contracts/experiment_contract.json",
        start=day,
        end=day,
        day_reader=lambda *_: raw.copy(deep=True),
        calendar=[day],
        sample_instruments=None,
        audit_only=True,
    )

    quality = json.loads((staging / "quality_report.json").read_text(encoding="utf-8"))
    manifest = json.loads((staging / "staging_manifest.json").read_text(encoding="utf-8"))
    missing = json.loads((staging / "coverage_missing_by_day.json").read_text(encoding="utf-8"))

    assert quality["sample_scope"] is False
    assert quality["status"] == "BLOCKED"
    assert quality["coverage_gate"]["status"] == "BLOCKED"
    assert quality["coverage_gate"]["expected_static_csi300"] == 300
    assert quality["coverage_gate"]["denominator_relaxed"] is False
    assert quality["coverage_by_day"]["2022-12-01"]["valid_instrument_count"] == 299
    assert quality["coverage_by_day"]["2022-12-01"]["ratio"] == pytest.approx(299 / 300)
    assert quality["coverage_missing_count"] == 1
    assert missing == quality["coverage_missing_records"]
    assert missing[0]["instrument"] == universe[-1]
    assert missing[0]["reason"] == "NO_1M_DATA"
    assert manifest["status"] == "QUALITY_BLOCKED"
    assert manifest["universe_scope"] == "FULL_CSI300"
    assert manifest["universe_count"] == 300
    assert manifest["sample_scope"] is False
    assert manifest["audit_only"] is True
    assert manifest["coverage_denominator_relaxed"] is False


def test_explicit_sample_audit_only_is_the_only_not_applicable_coverage_branch(tmp_path: Path) -> None:
    provider = make_source_provider(tmp_path)
    day = pd.Timestamp("2022-12-01")
    sample = ["SH600000", "SZ000151"]
    raw = synthetic_1m("2022-12-01", instruments=("SH600000",))

    staging = builder.build_staging(
        source_provider=provider,
        staging_base=tmp_path / "staging",
        config_path=ROOT / "configs/model_b_15m_provider_1445.json",
        contract_path=ROOT / "contracts/experiment_contract.json",
        start=day,
        end=day,
        day_reader=lambda *_: raw.copy(deep=True),
        calendar=[day],
        sample_instruments=sample,
        audit_only=True,
    )

    quality = json.loads((staging / "quality_report.json").read_text(encoding="utf-8"))
    manifest = json.loads((staging / "staging_manifest.json").read_text(encoding="utf-8"))
    missing = json.loads((staging / "coverage_missing_by_day.json").read_text(encoding="utf-8"))

    assert quality["sample_scope"] is True
    assert quality["status"] == "SAMPLE_AUDIT_ONLY"
    assert quality["coverage_gate"]["status"] == "NOT_APPLICABLE_SAMPLE"
    assert quality["coverage_gate"]["expected_static_csi300"] == 300
    assert quality["coverage_gate"]["denominator_relaxed"] is False
    assert quality["coverage_missing_count"] == 1
    assert missing == quality["coverage_missing_records"]
    assert missing[0]["instrument"] == "SZ000151"
    assert missing[0]["reason"] == "NO_1M_DATA"
    assert manifest["status"] == "AUDIT_ONLY_COMPLETE"
    assert manifest["universe_scope"] == "SAMPLE"
    assert manifest["universe_count"] == 2
    assert manifest["sample_scope"] is True
    assert manifest["audit_only"] is True


def test_csi300_must_be_exactly_300(tmp_path: Path) -> None:
    path = tmp_path / "csi300.txt"
    path.write_text("\n".join(f"SH{600000+i:06d}" for i in range(299)), encoding="utf-8")
    with pytest.raises(builder.ProviderBuildError, match="exactly 300"):
        builder.read_csi300_records(path)


def test_windows_crlf_csi300_is_staged_byte_exact_and_hash_exact(tmp_path: Path) -> None:
    provider = make_source_provider(tmp_path)
    source_csi300 = provider / "instruments" / "csi300.txt"
    # Force Windows CRLF bytes. Path.read_text(...).write_text(...) would normalize
    # these bytes on non-Windows runtimes and must therefore never be used here.
    lf = source_csi300.read_bytes().replace(b"\r\n", b"\n")
    source_csi300.write_bytes(lf.replace(b"\n", b"\r\n"))
    assert b"\r\n" in source_csi300.read_bytes()

    day = pd.Timestamp("2022-12-01")
    raw = synthetic_1m("2022-12-01", instruments=("SH600000",))
    staging = builder.build_staging(
        source_provider=provider,
        staging_base=tmp_path / "staging",
        config_path=ROOT / "configs/model_b_15m_provider_1445.json",
        contract_path=ROOT / "contracts/experiment_contract.json",
        start=day,
        end=day,
        day_reader=lambda *_: raw.copy(deep=True),
        calendar=[day],
        sample_instruments=["SH600000"],
        audit_only=True,
    )
    staged_csi300 = staging / "instruments" / "csi300.txt"
    assert staged_csi300.read_bytes() == source_csi300.read_bytes()
    assert builder.sha256_file(staged_csi300) == builder.sha256_file(source_csi300)
    assert not staged_csi300.with_suffix(staged_csi300.suffix + ".tmp").exists()


def test_fresh_resume_and_source_hash_mismatch_fail_closed(tmp_path: Path) -> None:
    provider = make_source_provider(tmp_path)
    config = ROOT / "configs/model_b_15m_provider_1445.json"
    contract = ROOT / "contracts/experiment_contract.json"
    day = pd.Timestamp("2022-12-01")
    base_raw = synthetic_1m("2022-12-01", instruments=("SH600000", "SZ000151"))

    def reader(_: pd.Timestamp, __):
        return base_raw.copy(deep=True)

    staging = builder.build_staging(
        source_provider=provider, staging_base=tmp_path / "staging", config_path=config, contract_path=contract,
        start=day, end=day, day_reader=reader, calendar=[day], sample_instruments=["SH600000", "SZ000151"], audit_only=True,
    )
    assert json.loads((staging / "staging_manifest.json").read_text())["status"] == "AUDIT_ONLY_COMPLETE"

    resumed = builder.build_staging(
        source_provider=provider, staging_base=tmp_path / "staging", config_path=config, contract_path=contract,
        start=day, end=day, day_reader=reader, calendar=[day], sample_instruments=["SH600000", "SZ000151"], audit_only=True,
    )
    assert resumed == staging

    changed = base_raw.copy(deep=True)
    changed.loc[0, "close"] += 0.5

    def changed_reader(_: pd.Timestamp, __):
        return changed.copy(deep=True)

    with pytest.raises(builder.ProviderBuildError, match=builder.STOP_CONTENT):
        builder.build_staging(
            source_provider=provider, staging_base=tmp_path / "staging", config_path=config, contract_path=contract,
            start=day, end=day, day_reader=changed_reader, calendar=[day], sample_instruments=["SH600000", "SZ000151"], audit_only=True,
        )


def test_resume_output_file_hash_mismatch_fails_closed(tmp_path: Path) -> None:
    provider = make_source_provider(tmp_path)
    day = pd.Timestamp("2022-12-01")
    raw = synthetic_1m("2022-12-01", instruments=("SH600000",))
    staging = builder.build_staging(
        source_provider=provider, staging_base=tmp_path / "staging",
        config_path=ROOT / "configs/model_b_15m_provider_1445.json", contract_path=ROOT / "contracts/experiment_contract.json",
        start=day, end=day, day_reader=lambda *_: raw.copy(deep=True), calendar=[day], sample_instruments=["SH600000"], audit_only=True,
    )
    part = staging / "daily" / "2022-12-01.csv"
    part.write_text(part.read_text(encoding="utf-8") + "corrupt\n", encoding="utf-8")
    with pytest.raises(builder.ProviderBuildError, match=builder.STOP_CONTENT):
        builder.build_staging(
            source_provider=provider, staging_base=tmp_path / "staging",
            config_path=ROOT / "configs/model_b_15m_provider_1445.json", contract_path=ROOT / "contracts/experiment_contract.json",
            start=day, end=day, day_reader=lambda *_: raw.copy(deep=True), calendar=[day], sample_instruments=["SH600000"], audit_only=True,
        )


def test_test_date_read_is_locked(tmp_path: Path) -> None:
    provider = make_source_provider(tmp_path)
    with pytest.raises(builder.ProviderBuildError, match=builder.STOP_TEST):
        builder.build_staging(
            source_provider=provider, staging_base=tmp_path / "staging",
            config_path=ROOT / "configs/model_b_15m_provider_1445.json", contract_path=ROOT / "contracts/experiment_contract.json",
            start=pd.Timestamp("2023-01-05"), end=pd.Timestamp("2023-01-05"),
            day_reader=lambda *_: synthetic_1m("2023-01-05"), calendar=[pd.Timestamp("2023-01-05")],
            sample_instruments=["SH600000"], audit_only=True,
        )


def test_roundtrip_float32_mismatch_stops_equivalence() -> None:
    expected = pd.DataFrame([{
        "instrument": "SH600000", "datetime": pd.Timestamp("2022-12-01 09:45"),
        "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 10.0, "amount": 15.0,
    }])
    observed = expected.copy(deep=True)
    ok, evidence = materialize.float32_equal_frames(expected, observed)
    assert ok and evidence["reason"] == ""
    observed.loc[0, "close"] = 1.6
    ok2, evidence2 = materialize.float32_equal_frames(expected, observed)
    assert not ok2 and evidence2["reason"] == "float32_value_mismatch"


def test_publish_default_is_dry_run_and_existing_mismatch_fails(tmp_path: Path) -> None:
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / "data.bin").write_bytes(b"abc")
    digest = publisher.tree_sha(candidate)
    (candidate / "model_b_provider_manifest.json").write_text(json.dumps({
        "status": "PASS", "roundtrip_float32_equal": True, "calendar_exact": True, "provider_tree_sha256": digest
    }), encoding="utf-8")
    target = tmp_path / "target"
    result = publisher.publish(candidate, target, execute=False)
    assert result.startswith("DRY_RUN_ONLY")
    assert not target.exists()

    target.mkdir()
    (target / "data.bin").write_bytes(b"different")
    target_digest = publisher.tree_sha(target)
    (target / "model_b_provider_manifest.json").write_text(json.dumps({
        "status": "PASS", "roundtrip_float32_equal": True, "calendar_exact": True, "provider_tree_sha256": target_digest
    }), encoding="utf-8")
    with pytest.raises(publisher.PublishError, match="differs"):
        publisher.publish(candidate, target, execute=False)


@pytest.fixture(scope="module")
def full_staging_fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("full_staging")
    provider = make_source_provider(root)
    records = builder.read_csi300_records(provider / "instruments" / "csi300.txt")
    universe = [row["instrument"] for row in records]
    raw = synthetic_1m("2022-12-01", instruments=tuple(universe))
    day = pd.Timestamp("2022-12-01")
    staging = builder.build_staging(
        source_provider=provider,
        staging_base=root / "staging",
        config_path=ROOT / "configs/model_b_15m_provider_1445.json",
        contract_path=ROOT / "contracts/experiment_contract.json",
        start=day,
        end=day,
        day_reader=lambda *_: raw.copy(deep=True),
        calendar=[day],
        sample_instruments=None,
        audit_only=False,
    )
    manifest = json.loads((staging / "staging_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "STAGING_COMPLETE"
    assert manifest["identity"]["scope"]["universe_scope"] == "FULL_CSI300"
    return provider, staging


def _copy_staging(src: Path, dst: Path) -> Path:
    import shutil
    shutil.copytree(src, dst)
    return dst


def test_first_slot_and_inf_semantics_remain_strict_skip() -> None:
    day = pd.Timestamp("2022-12-01")
    raw = synthetic_1m("2022-12-01", instruments=("SH600000",))
    first_slot = pd.date_range("2022-12-01 09:31", "2022-12-01 09:45", freq="1min")
    first_missing = raw.loc[~raw["datetime"].isin(first_slot)].copy()
    bars, audit = builder.aggregate_instrument_day(
        builder.normalize_qlib_1m_frame(first_missing), day=day, instrument="SH600000"
    )
    assert bars.empty and audit["reason"] == "FIRST_SLOT_MISSING"

    with_inf = raw.copy(deep=True)
    with_inf.loc[with_inf["datetime"].eq(pd.Timestamp("2022-12-01 10:02")), "amount"] = np.inf
    bars2, audit2 = builder.aggregate_instrument_day(
        builder.normalize_qlib_1m_frame(with_inf), day=day, instrument="SH600000"
    )
    assert bars2.empty and audit2["reason"].startswith("INVALID_OHLCVA_")


def _coverage_299_from_two_instrument_audit(audits: pd.DataFrame, *, bad_instrument: str) -> dict:
    day = str(audits.iloc[0]["date"])
    extras = []
    for i in range(298):
        extras.append({
            "date": day,
            "instrument": f"ZZ{i:06d}",
            "status": "VALID",
            "reason": "",
            "missing_type": "",
            "actual_bar_count": 15,
            "last_timestamp": f"{day}T14:45:00",
        })
    combined = pd.concat([audits, pd.DataFrame(extras)], ignore_index=True)
    assert len(combined) == 300
    report = builder.quality_report_from_parts(
        day_audits=[combined], daily_parts=[pd.DataFrame()], expected_denominator=300, sample_scope=False
    )
    assert report["coverage_by_day"][day]["valid_instrument_count"] == 299
    assert report["coverage_by_day"][day]["ratio"] == pytest.approx(299 / 300)
    assert report["coverage_gate"]["status"] == "BLOCKED"
    assert report["coverage_gate"]["expected_static_csi300"] == 300
    assert report["coverage_gate"]["denominator_relaxed"] is False
    missing = report["coverage_missing_records"]
    assert len(missing) == 1 and missing[0]["instrument"] == bad_instrument
    return report


def test_duplicate_minute_skips_only_affected_instrument_day_and_keeps_299_coverage() -> None:
    day = pd.Timestamp("2022-12-01")
    raw = synthetic_1m("2022-12-01", instruments=("SH600000", "SZ000001"))
    duplicate_row = raw.loc[
        (raw["instrument"] == "SH600000")
        & (raw["datetime"] == pd.Timestamp("2022-12-01 10:02:00"))
    ].copy()
    raw = pd.concat([raw, duplicate_row], ignore_index=True)

    normalized = builder.normalize_qlib_1m_frame(raw)
    assert len(normalized) == len(raw)  # normalization must preserve attributable duplicates
    bars, audits = builder.aggregate_day_frame(
        normalized, day=day, universe=["SH600000", "SZ000001"]
    )

    assert len(bars) == 15
    assert set(bars["instrument"]) == {"SZ000001"}
    bad = audits.loc[audits["instrument"].eq("SH600000")].iloc[0]
    good = audits.loc[audits["instrument"].eq("SZ000001")].iloc[0]
    assert bad["status"] == builder.SKIPPED_MISSING_DATA
    assert bad["missing_type"] == "DUPLICATE_MINUTE_COORDINATE"
    assert bool(bad["feature_calculation_allowed"]) is False
    assert bad["raw_row_count"] == 226
    assert bad["duplicate_count"] == 2
    assert bad["duplicate_key_count"] == 1
    assert bad["duplicate_timestamps"] == [pd.Timestamp("2022-12-01 10:02:00").isoformat()]
    assert bad["actual_bar_count"] == 0
    assert bad["last_timestamp"] == pd.Timestamp("2022-12-01 14:45:00").isoformat()
    assert good["status"] == "VALID"
    assert good["actual_bar_count"] == 15

    report = _coverage_299_from_two_instrument_audit(audits, bad_instrument="SH600000")
    missing = report["coverage_missing_records"][0]
    assert missing["duplicate_count"] == 2
    assert missing["duplicate_timestamps"] == [pd.Timestamp("2022-12-01 10:02:00").isoformat()]


def test_unexpected_minute_coordinate_skips_only_affected_instrument_day_and_keeps_299_coverage() -> None:
    day = pd.Timestamp("2022-12-01")
    raw = synthetic_1m("2022-12-01", instruments=("SH600000", "SZ000001"))
    extra = raw.loc[(raw["instrument"] == "SH600000")].iloc[[0]].copy()
    extra["datetime"] = pd.Timestamp("2022-12-01 15:00:00")
    raw = pd.concat([raw, extra], ignore_index=True)

    bars, audits = builder.aggregate_day_frame(
        raw, day=day, universe=["SH600000", "SZ000001"]
    )
    assert len(bars) == 15
    assert set(bars["instrument"]) == {"SZ000001"}
    bad = audits.loc[audits["instrument"].eq("SH600000")].iloc[0]
    good = audits.loc[audits["instrument"].eq("SZ000001")].iloc[0]
    assert bad["status"] == builder.SKIPPED_MISSING_DATA
    assert bad["missing_type"] == "UNEXPECTED_MINUTE_COORDINATE"
    assert bad["unexpected_minute_count"] == 1
    assert bad["unexpected_minute_timestamps"] == [pd.Timestamp("2022-12-01 15:00:00").isoformat()]
    assert bad["actual_bar_count"] == 0
    assert bad["last_timestamp"] == pd.Timestamp("2022-12-01 15:00:00").isoformat()
    assert good["status"] == "VALID"
    assert good["actual_bar_count"] == 15
    assert pd.to_datetime(bars["datetime"]).max() == pd.Timestamp("2022-12-01 14:45:00")

    report = _coverage_299_from_two_instrument_audit(audits, bad_instrument="SH600000")
    missing = report["coverage_missing_records"][0]
    assert missing["missing_type"] == "UNEXPECTED_MINUTE_COORDINATE"
    assert missing["unexpected_minute_timestamps"] == [pd.Timestamp("2022-12-01 15:00:00").isoformat()]


def test_out_of_scope_date_row_globally_stops_before_day_filtering() -> None:
    day = pd.Timestamp("2022-12-01")
    raw = synthetic_1m("2022-12-01", instruments=("SH600000", "SZ000001"))
    foreign = raw.loc[raw["instrument"].eq("SH600000")].iloc[[0]].copy()
    foreign["datetime"] = pd.Timestamp("2022-12-02 09:31:00")
    raw = pd.concat([raw, foreign], ignore_index=True)

    with pytest.raises(builder.ProviderBuildError, match="OUT_OF_SCOPE_DATE"):
        builder.aggregate_day_frame(raw, day=day, universe=["SH600000", "SZ000001"])


def test_out_of_scope_instrument_row_globally_stops_before_universe_filtering() -> None:
    day = pd.Timestamp("2022-12-01")
    raw = synthetic_1m("2022-12-01", instruments=("SH600000", "SZ000001"))
    foreign = raw.loc[raw["instrument"].eq("SH600000")].iloc[[0]].copy()
    foreign["instrument"] = "SH601999"
    raw = pd.concat([raw, foreign], ignore_index=True)

    with pytest.raises(builder.ProviderBuildError, match="OUT_OF_SCOPE_INSTRUMENT"):
        builder.aggregate_day_frame(raw, day=day, universe=["SH600000", "SZ000001"])


def test_local_bad_instrument_still_skips_without_affecting_valid_peer_after_scope_guard() -> None:
    day = pd.Timestamp("2022-12-01")
    raw = synthetic_1m("2022-12-01", instruments=("SH600000", "SZ000001"))
    duplicate = raw.loc[
        raw["instrument"].eq("SH600000")
        & raw["datetime"].eq(pd.Timestamp("2022-12-01 10:02:00"))
    ].copy()
    raw = pd.concat([raw, duplicate], ignore_index=True)

    bars, audits = builder.aggregate_day_frame(
        raw, day=day, universe=["SH600000", "SZ000001"]
    )
    assert len(bars) == 15
    assert set(bars["instrument"]) == {"SZ000001"}
    bad = audits.loc[audits["instrument"].eq("SH600000")].iloc[0]
    good = audits.loc[audits["instrument"].eq("SZ000001")].iloc[0]
    assert bad["status"] == builder.SKIPPED_MISSING_DATA
    assert bad["missing_type"] == "DUPLICATE_MINUTE_COORDINATE"
    assert good["status"] == "VALID"
    report = _coverage_299_from_two_instrument_audit(audits, bad_instrument="SH600000")
    assert report["coverage_by_day"]["2022-12-01"]["valid_instrument_count"] == 299


def test_unassignable_schema_error_still_globally_stops() -> None:
    raw = synthetic_1m("2022-12-01", instruments=("SH600000",)).drop(columns=["instrument"])
    with pytest.raises(builder.ProviderBuildError, match="missing Qlib columns"):
        builder.normalize_qlib_1m_frame(raw)


def test_resume_identity_binds_scope_and_finalize_only_does_not_read_source(tmp_path: Path) -> None:
    provider = make_source_provider(tmp_path)
    day = pd.Timestamp("2022-12-01")
    raw = synthetic_1m("2022-12-01", instruments=("SH600000", "SZ000151"))
    kwargs = dict(
        source_provider=provider,
        staging_base=tmp_path / "staging",
        config_path=ROOT / "configs/model_b_15m_provider_1445.json",
        contract_path=ROOT / "contracts/experiment_contract.json",
        start=day,
        end=day,
        calendar=[day],
        sample_instruments=["SH600000", "SZ000151"],
        audit_only=True,
    )
    staging = builder.build_staging(day_reader=lambda *_: raw.copy(deep=True), **kwargs)
    manifest = json.loads((staging / "staging_manifest.json").read_text(encoding="utf-8"))
    scope = manifest["identity"]["scope"]
    assert scope["start"] == "2022-12-01" and scope["end"] == "2022-12-01"
    assert scope["development_calendar_sha256"] == builder.sha256_json(["2022-12-01"])
    assert scope["universe_scope"] == "SAMPLE"
    assert scope["universe_count"] == 2
    assert scope["audit_only"] is True
    assert scope["source_csi300_sha256"] == builder.sha256_file(provider / "instruments" / "csi300.txt")

    def must_not_read(*_):
        raise AssertionError("finalize-only must not read 1m")

    finalized = builder.build_staging(day_reader=must_not_read, finalize_only=True, **kwargs)
    final_manifest = json.loads((finalized / "staging_manifest.json").read_text(encoding="utf-8"))
    assert final_manifest["last_run_mode"] == "FINALIZE_ONLY"

    tampered = dict(manifest["identity"])
    tampered["scope"] = dict(tampered["scope"])
    tampered["scope"]["start"] = "2022-11-30"
    with pytest.raises(builder.ProviderBuildError, match=builder.STOP_CONTENT):
        builder._validate_existing_staging(staging, tampered)


def test_finalize_only_requires_existing_same_scope(tmp_path: Path) -> None:
    provider = make_source_provider(tmp_path)
    day = pd.Timestamp("2022-12-01")
    raw = synthetic_1m("2022-12-01", instruments=("SH600000",))
    with pytest.raises(builder.ProviderBuildError, match="finalize-only requires"):
        builder.build_staging(
            source_provider=provider,
            staging_base=tmp_path / "staging",
            config_path=ROOT / "configs/model_b_15m_provider_1445.json",
            contract_path=ROOT / "contracts/experiment_contract.json",
            start=day,
            end=day,
            day_reader=lambda *_: raw.copy(deep=True),
            calendar=[day],
            sample_instruments=["SH600000"],
            audit_only=True,
            finalize_only=True,
        )


def test_builder_and_materialize_hard_validate_model_contract(tmp_path: Path, full_staging_fixture) -> None:
    contract = json.loads((ROOT / "contracts/experiment_contract.json").read_text(encoding="utf-8"))
    contract["label_definition"] = "label = SAME_DAY"
    bad = tmp_path / "bad_contract.json"
    bad.write_text(json.dumps(contract, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(builder.ProviderBuildError, match=r"T\+1 label isolation"):
        builder.validate_experiment_contract(contract)
    with pytest.raises(materialize.MaterializeError, match=r"T\+1 label isolation"):
        materialize.validate_experiment_contract(contract)
    _, staging = full_staging_fixture
    with pytest.raises(materialize.MaterializeError, match=r"T\+1 label isolation"):
        materialize.verify_staging_snapshot(staging, bad)


def test_materialize_preflight_accepts_untouched_full_snapshot(full_staging_fixture) -> None:
    _, staging = full_staging_fixture
    result = materialize.verify_staging_snapshot(staging, ROOT / "contracts/experiment_contract.json")
    assert result["model_contract"]["sequence_bars"] == 45
    assert result["model_contract"]["sequence_dims"] == 270
    assert result["model_contract"]["raw31_dims"] == 31
    assert result["model_contract"]["total_dims"] == 301
    assert result["model_contract"]["label_horizon"] == "T+1"
    assert result["model_contract"]["label_is_model_input"] is False
    assert len(result["expected_universe"]) == 300


@pytest.mark.parametrize("tamper", ["bars", "audit", "csi300", "calendar", "quality", "extra_daily"])
def test_materialize_preflight_rejects_any_staging_snapshot_tamper(
    tmp_path: Path, full_staging_fixture, tamper: str
) -> None:
    _, source = full_staging_fixture
    staging = _copy_staging(source, tmp_path / "staging")
    if tamper == "bars":
        path = staging / "daily" / "2022-12-01.csv"
        path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    elif tamper == "audit":
        path = staging / "daily_audit" / "2022-12-01.json"
        path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    elif tamper == "csi300":
        path = staging / "instruments" / "csi300.txt"
        path.write_text(path.read_text(encoding="utf-8").replace("SH600000", "SH699999", 1), encoding="utf-8")
    elif tamper == "calendar":
        path = staging / "calendars" / "15min_expected.txt"
        path.write_text(path.read_text(encoding="utf-8").replace("14:45:00", "15:00:00", 1), encoding="utf-8")
    elif tamper == "quality":
        path = staging / "quality_report.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["nan_gate"]["relaxed"] = True
        path.write_text(json.dumps(payload), encoding="utf-8")
    else:
        (staging / "daily" / "2022-12-02.csv").write_text("instrument,datetime\n", encoding="utf-8")
    with pytest.raises(materialize.MaterializeError, match=materialize.STOP_STAGING):
        materialize.verify_staging_snapshot(staging, ROOT / "contracts/experiment_contract.json")


def test_materialize_boundary_revalidates_before_dump_bin(tmp_path: Path, full_staging_fixture, monkeypatch) -> None:
    _, source = full_staging_fixture
    staging = _copy_staging(source, tmp_path / "staging")
    bars = staging / "daily" / "2022-12-01.csv"
    bars.write_text(bars.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    def forbidden_dump(**_):
        raise AssertionError("dump_bin must not run before staging preflight passes")

    monkeypatch.setattr(materialize, "_run_dump_bin", forbidden_dump)
    with pytest.raises(materialize.MaterializeError, match=materialize.STOP_STAGING):
        materialize.materialize(
            staging_dir=staging,
            work_root=tmp_path / "work",
            dump_bin=tmp_path / "dump_bin.py",
            python_exe="python",
            contract_path=ROOT / "contracts/experiment_contract.json",
        )
    assert not (tmp_path / "work").exists()


def test_materialize_scope_test_boundary_and_build_id_are_fail_closed(tmp_path: Path, full_staging_fixture) -> None:
    _, source = full_staging_fixture
    staging = _copy_staging(source, tmp_path / "staging")
    manifest_path = staging / "staging_manifest.json"
    provider_path = staging / "provider_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["identity"]["scope"]["end"] = "2023-01-05"
    manifest["final_identity"]["scope"]["end"] = "2023-01-05"
    manifest["scope_end"] = "2023-01-05"
    manifest["scope_id"] = materialize.sha256_json(manifest["identity"]["scope"])
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    provider_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(materialize.MaterializeError, match="Test-crossing scope"):
        materialize.verify_staging_snapshot(staging, ROOT / "contracts/experiment_contract.json")

    staging2 = _copy_staging(source, tmp_path / "staging2")
    for name in ("staging_manifest.json", "provider_manifest.json"):
        path = staging2 / name
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["build_id"] = "0" * 64
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(materialize.MaterializeError, match="build_id"):
        materialize.verify_staging_snapshot(staging2, ROOT / "contracts/experiment_contract.json")


def test_materialized_qlib_csi300_must_be_exact_300_and_equal_source() -> None:
    expected = [f"SH{i:06d}" for i in range(300)]
    audit = materialize._validate_qlib_csi300_members(expected, list(reversed(expected)))
    assert audit["status"] == "PASS" and audit["resolved_count"] == 300
    with pytest.raises(materialize.MaterializeError, match="exactly 300"):
        materialize._validate_qlib_csi300_members(expected, expected[:-1])
    changed = expected.copy()
    changed[-1] = "SZ999999"
    with pytest.raises(materialize.MaterializeError, match="differs"):
        materialize._validate_qlib_csi300_members(expected, changed)


def test_incomplete_instrument_day_has_no_feature_row_and_other_instrument_is_unaffected() -> None:
    day = pd.Timestamp("2022-12-01")
    raw = synthetic_1m("2022-12-01", instruments=("SH600000", "SZ000001"))
    missing = pd.Timestamp("2022-12-01 10:02:00")
    raw = raw.loc[~((raw["instrument"] == "SH600000") & (raw["datetime"] == missing))].copy()

    bars, audits = builder.aggregate_day_frame(
        raw, day=day, universe=["SH600000", "SZ000001"]
    )

    assert len(bars) == 15
    assert set(bars["instrument"]) == {"SZ000001"}
    bad = audits.loc[audits["instrument"].eq("SH600000")].iloc[0]
    good = audits.loc[audits["instrument"].eq("SZ000001")].iloc[0]
    assert bad["status"] == builder.SKIPPED_MISSING_DATA
    assert bool(bad["feature_calculation_allowed"]) is False
    assert bad["actual_bar_count"] == 14
    assert bad["last_timestamp"] == pd.Timestamp("2022-12-01 14:45:00").isoformat()
    assert good["status"] == "VALID"
    assert bool(good["feature_calculation_allowed"]) is True
    assert good["actual_bar_count"] == 15


def test_coverage_denominator_stays_300_and_skip_audit_is_explicit() -> None:
    day = "2022-12-01"
    audits = pd.DataFrame([
        {
            "date": day,
            "instrument": f"SH{i:06d}",
            "status": "VALID" if i < 299 else builder.SKIPPED_MISSING_DATA,
            "reason": "PARTIAL_SLOT_10:15" if i == 299 else "",
            "missing_type": "PARTIAL_SLOT_10:15" if i == 299 else "",
            "actual_bar_count": 14 if i == 299 else 15,
            "last_timestamp": "2022-12-01T14:45:00",
        }
        for i in range(300)
    ])
    report = builder.quality_report_from_parts(
        day_audits=[audits], daily_parts=[pd.DataFrame()], expected_denominator=300, sample_scope=False
    )
    assert report["coverage_gate"]["status"] == "BLOCKED"
    assert report["coverage_gate"]["expected_static_csi300"] == 300
    assert report["coverage_gate"]["denominator_relaxed"] is False
    assert report["coverage_by_day"][day]["valid_instrument_count"] == 299
    assert report["coverage_by_day"][day]["ratio"] == pytest.approx(299 / 300)
    assert report["coverage_missing_count"] == 1
    missing = report["coverage_missing_records"][0]
    assert missing == {
        "date": day,
        "instrument": "SH000299",
        "status": "skipped_missing_data",
        "missing_type": "PARTIAL_SLOT_10:15",
        "reason": "PARTIAL_SLOT_10:15",
        "raw_row_count": 0,
        "actual_bar_count": 14,
        "last_timestamp": "2022-12-01T14:45:00",
        "duplicate_count": 0,
        "duplicate_timestamps": [],
        "unexpected_minute_count": 0,
        "unexpected_minute_timestamps": [],
    }


def test_feature_eligibility_blocks_45bar_301_calculation_on_any_incomplete_day() -> None:
    days = [pd.Timestamp("2022-11-29"), pd.Timestamp("2022-11-30"), pd.Timestamp("2022-12-01")]
    parts = []
    for day in days:
        raw = synthetic_1m(str(day.date()), instruments=("SH600000",))
        bars, audit = builder.aggregate_instrument_day(
            builder.normalize_qlib_1m_frame(raw), day=day, instrument="SH600000"
        )
        assert audit["status"] == "VALID"
        parts.append(bars)
    all_bars = pd.concat(parts, ignore_index=True)
    allowed = builder.feature_row_eligibility(all_bars, instrument="SH600000", trade_dates=days)
    assert allowed["feature_calculation_allowed"] is True
    assert allowed["skipped_missing_data"] == []

    incomplete = all_bars.loc[
        ~((all_bars["datetime"] == pd.Timestamp("2022-11-30 10:15:00")) & (all_bars["instrument"] == "SH600000"))
    ].copy()
    blocked = builder.feature_row_eligibility(incomplete, instrument="SH600000", trade_dates=days)
    assert blocked["feature_calculation_allowed"] is False
    assert len(blocked["skipped_missing_data"]) == 1
    assert blocked["skipped_missing_data"][0]["date"] == "2022-11-30"
    assert blocked["skipped_missing_data"][0]["actual_bar_count"] == 14
    assert blocked["coverage_denominator"] == 300
