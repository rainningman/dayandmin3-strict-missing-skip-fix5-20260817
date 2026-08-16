from __future__ import annotations

import copy
import csv
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


interval = load_module("interval_semantics_fix3", "tools/audit_csi300_interval_semantics.py")
repair = load_module("repair_evidence_fix3", "tools/validate_model_b_repair_evidence.py")
CONTRACT = json.loads((ROOT / "contracts/model_b_universe_contract.json").read_text(encoding="utf-8"))


def reported_38_fixture() -> list[dict]:
    rows: list[dict] = []
    for i in range(16):
        rows.append({
            "instrument": f"INACTIVE{i:02d}", "date": "2022-12-01",
            "static_active_on_date": False, "daily_traded": False,
            "minute_row_count": 0, "minute_finite_ohlcva_rows": 0,
        })
    for date in ("2022-12-01", "2022-12-02"):
        rows.append({
            "instrument": "SZ302132", "date": date,
            "static_active_on_date": False, "daily_traded": True,
            "minute_row_count": 0, "minute_finite_ohlcva_rows": 0,
        })
    for i in range(20):
        rows.append({
            "instrument": f"BADMIN{i:02d}", "date": "2022-12-02",
            "static_active_on_date": True, "daily_traded": True,
            "minute_row_count": 241 if i % 2 == 0 else 271,
            "minute_finite_ohlcva_rows": 0,
        })
    assert len(rows) == 38
    return rows


def authoritative_keys(rows: list[dict] | None = None) -> set[tuple[str, str]]:
    source = reported_38_fixture() if rows is None else rows
    return {(str(row["instrument"]).upper(), str(row["date"])) for row in source}


def static_csi300_rows() -> list[tuple[str, str, str]]:
    rows = [("SZ302132", "2025-02-17", "2026-07-31")]
    rows.extend((f"SH{600000 + i:06d}", "2020-01-01", "2026-07-31") for i in range(299))
    assert len(rows) == 300 and len({row[0] for row in rows}) == 300
    return rows


def write_csi300(path: Path, rows: list[tuple[str, str, str]]) -> None:
    path.write_bytes("".join(f"{i}\t{s}\t{e}\r\n" for i, s, e in rows).encode("utf-8"))


def write_pit(path: Path, rows: list[tuple[str, str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["instrument", "start", "end"])
        writer.writerows(rows)


def make_membership_runtime(tmp_path: Path) -> dict:
    tmp_path.mkdir(parents=True, exist_ok=True)
    rows = static_csi300_rows()
    csi = tmp_path / "csi300.txt"
    write_csi300(csi, rows)

    tree = tmp_path / "membership_lineage"
    tree.mkdir()
    generator = tree / "extract_membership.py"
    generator.write_text("# frozen PIT membership extractor\n", encoding="utf-8")
    config = tree / "query.json"
    config.write_text('{"index":"CSI300","pit":true}\n', encoding="utf-8")
    pit = tree / "pit_membership.csv"
    write_pit(pit, rows)

    payload = interval.derive_membership_payload(rows, rows)
    evidence = {
        "schema_version": 1,
        "claim": "CSI300_MEMBERSHIP_INTERVAL",
        "proof_is_daily_trade_only": False,
        "csi300_file_sha256": interval.sha256_file(csi),
        "source_lineage": {
            "source_description": "frozen PIT CSI300 membership lineage",
            "source_tree_sha256": interval.tree_sha256(tree),
            "generator_or_extractor_relpath": "extract_membership.py",
            "generator_or_extractor_sha256": interval.sha256_file(generator),
            "config_or_query_relpath": "query.json",
            "config_or_query_sha256": interval.sha256_file(config),
        },
        "pit_membership_source_sha256": interval.sha256_file(pit),
        "pit_membership_payload": payload,
        "pit_membership_payload_sha256": interval.sha256_json(payload),
    }
    evidence_file = tmp_path / "membership_evidence.json"
    evidence_file.write_text(json.dumps(evidence, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "evidence": evidence,
        "evidence_file": evidence_file,
        "csi": csi,
        "pit": pit,
        "tree": tree,
        "generator": generator,
        "config": config,
        "rows": rows,
    }


def rewrite_membership_evidence(runtime: dict) -> None:
    runtime["evidence_file"].write_text(
        json.dumps(runtime["evidence"], ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def refresh_membership_hashes(runtime: dict, *, payload: bool = False) -> None:
    runtime["evidence"]["csi300_file_sha256"] = interval.sha256_file(runtime["csi"])
    runtime["evidence"]["pit_membership_source_sha256"] = interval.sha256_file(runtime["pit"])
    runtime["evidence"]["source_lineage"]["source_tree_sha256"] = interval.tree_sha256(runtime["tree"])
    if payload:
        runtime["evidence"]["pit_membership_payload_sha256"] = interval.sha256_json(
            runtime["evidence"]["pit_membership_payload"]
        )
    rewrite_membership_evidence(runtime)


def validate_membership(runtime: dict):
    return interval.validate_membership_evidence(
        runtime["evidence"],
        contract=CONTRACT,
        membership_evidence_file=runtime["evidence_file"],
        csi300_file=runtime["csi"],
        pit_membership_source=runtime["pit"],
        lineage_source_tree_root=runtime["tree"],
    )


def make_authoritative_runtime(tmp_path: Path, rows: list[dict] | None = None) -> dict:
    tmp_path.mkdir(parents=True, exist_ok=True)
    keys = sorted(authoritative_keys(rows))
    keyset = tmp_path / "authoritative_missing_keyset.csv"
    with keyset.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["instrument", "date"])
        writer.writerows(keys)
    canonical = [[instrument, date] for instrument, date in keys]
    manifest = {
        "schema_version": 1,
        "artifact_type": "MODEL_B_AUTHORITATIVE_MISSING_KEYSET",
        "keyset_sha256": interval.sha256_file(keyset),
        "canonical_keyset_sha256": interval.sha256_json(canonical),
        "key_count": len(keys),
        "coverage_denominator": 300,
        "development_read_hard_end": "2022-12-30",
        "test_start": "2023-01-05",
    }
    manifest_file = tmp_path / "authoritative_missing_keyset_manifest.json"
    manifest_file.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"keyset": keyset, "manifest": manifest_file, "manifest_payload": manifest, "keys": set(keys)}


def write_minute_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["instrument", "datetime", *repair.FIELDS])
        writer.writeheader()
        writer.writerows(rows)


def target_minute_rows() -> list[dict]:
    rows: list[dict] = []
    for i, ts in enumerate(repair.expected_minutes("2022-12-01")):
        close = 10.0 + i * 0.001
        rows.append({
            "instrument": "SH600000",
            "datetime": ts.strftime("%Y-%m-%d %H:%M"),
            "open": close,
            "high": close + 0.01,
            "low": close - 0.01,
            "close": close,
            "volume": 1000 + i,
            "amount": 10000 + i,
        })
    return rows


def make_repair_runtime(tmp_path: Path) -> dict:
    tmp_path.mkdir(parents=True, exist_ok=True)
    source_tree = tmp_path / "independent_source_tree"
    source_tree.mkdir()

    independence = source_tree / "independence_evidence.json"
    independence_payload = {
        "schema_version": 1,
        "evidence_kind": repair.INDEPENDENCE_EVIDENCE_KIND,
        "primary_source_id": "qlib_cn_data_1min_primary",
        "repair_source_id": "independent_vendor_real_1min",
        "source_independent": True,
        "source_frequency": "1min",
        "independence_basis": "separate vendor/source lineage from primary Qlib 1m provider",
        "provenance_record_id": "fixture-independent-source-001",
    }
    independence.write_text(json.dumps(independence_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    target_rows = target_minute_rows()
    parent = source_tree / "raw_parent_export.csv"
    parent_rows = list(target_rows) + [{
        "instrument": "SZ000001", "datetime": "2022-12-01 09:31",
        "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0, "amount": 1.0,
    }]
    write_minute_csv(parent, parent_rows)

    source_rows = source_tree / "source_rows.csv"
    write_minute_csv(source_rows, target_rows)

    builder = tmp_path / "future_repair_builder.py"
    builder.write_text("# evidence-only frozen future builder\n", encoding="utf-8")
    config = tmp_path / "repair_config.json"
    config.write_text('{"mode":"evidence_only"}\n', encoding="utf-8")
    output = tmp_path / "bound_output.bin"
    output.write_bytes(b"evidence-only output fixture")

    observed_payload = [ts.strftime("%Y-%m-%d %H:%M") for ts in repair.expected_minutes("2022-12-01")]
    evidence = {
        "schema_version": 1,
        "instrument": "SH600000",
        "date": "2022-12-01",
        "coverage_denominator": 300,
        "primary_source_id": "qlib_cn_data_1min_primary",
        "repair_source_id": "independent_vendor_real_1min",
        "source_independent": True,
        "independence_evidence_sha256": repair.sha256_file(independence),
        "independence_evidence_tree_relpath": "independence_evidence.json",
        "source_frequency": "1min",
        "source_tree_sha256": repair.tree_sha256(source_tree),
        "source_rows_sha256": repair.sha256_file(source_rows),
        "source_rows_tree_relpath": "source_rows.csv",
        "source_parent_tree_relpath": "raw_parent_export.csv",
        "source_parent_sha256": repair.sha256_file(parent),
        "source_rows_derivation": repair.SOURCE_ROWS_DERIVATION,
        "raw_row_count": 225,
        "raw_timestamp_min": "2022-12-01 09:31",
        "raw_timestamp_max": "2022-12-01 14:45",
        "selected_row_count": 225,
        "selected_timestamp_min": "2022-12-01 09:31",
        "selected_timestamp_max": "2022-12-01 14:45",
        "fields": list(repair.FIELDS),
        "missing_minute_count": 0,
        "duplicate_minute_count": 0,
        "nonfinite_value_count": 0,
        "observed_minutes_sha256": repair.sha256_json(observed_payload),
        "builder_sha256": repair.sha256_file(builder),
        "config_sha256": repair.sha256_file(config),
        "output_sha256": repair.sha256_file(output),
    }
    return {
        "evidence": evidence,
        "source_tree": source_tree,
        "source_rows": source_rows,
        "parent": parent,
        "independence": independence,
        "builder": builder,
        "config": config,
        "output": output,
    }


def refresh_repair_tree_hashes(runtime: dict) -> None:
    runtime["evidence"]["independence_evidence_sha256"] = repair.sha256_file(runtime["independence"])
    runtime["evidence"]["source_rows_sha256"] = repair.sha256_file(runtime["source_rows"])
    runtime["evidence"]["source_parent_sha256"] = repair.sha256_file(runtime["parent"])
    runtime["evidence"]["source_tree_sha256"] = repair.tree_sha256(runtime["source_tree"])


def validate_repair(runtime: dict):
    return repair.validate_repair_evidence(
        runtime["evidence"],
        source_tree_root=runtime["source_tree"],
        source_rows_file=runtime["source_rows"],
        independence_evidence_file=runtime["independence"],
        builder_file=runtime["builder"],
        config_file=runtime["config"],
        output_file=runtime["output"],
    )


# --- universe contract hard locks ---

def test_universe_contract_hard_locks_required_semantics() -> None:
    interval.validate_universe_contract(CONTRACT)
    assert CONTRACT["coverage_denominator"] == 300
    assert CONTRACT["membership_interval_is_data_availability_bound"] is False
    assert CONTRACT["inactive_member_may_be_synthetically_filled"] is False
    assert CONTRACT["repair_policy"]["coverage_denominator"] == 300
    assert CONTRACT["repair_policy"]["repair_overlay_construction_allowed_in_this_candidate"] is False
    missing_policy = CONTRACT["feature_missing_data_policy"]
    assert missing_policy["policy_id"] == "SKIP_INSTRUMENT_DATE_NO_FILL_V1"
    assert missing_policy["coverage_denominator"] == 300
    assert missing_policy["membership_interval_is_data_availability_bound"] is False
    assert missing_policy["incomplete_instrument_date_action"] == "skipped_missing_data"
    assert missing_policy["previous_close_fill_forbidden"] is True
    assert missing_policy["daily_frequency_substitution_forbidden"] is True
    assert missing_policy["synthetic_feature_row_forbidden"] is True
    assert CONTRACT["root_cause_policy"]["authoritative_missing_key_count"] == 38
    assert CONTRACT["development_read_hard_end"] == "2022-12-30"
    assert CONTRACT["test_start"] == "2023-01-05"
    assert CONTRACT["test_access_locked"] is True


@pytest.mark.parametrize(
    ("path", "bad_value"),
    [
        (("membership_interval_is_data_availability_bound",), True),
        (("inactive_member_may_be_synthetically_filled",), True),
        (("membership_interval_semantics", "csi300_unique_component_count"), 299),
        (("membership_interval_semantics", "pit_source_must_exact_match_all_static_rows"), False),
        (("repair_policy", "coverage_denominator"), 299),
        (("repair_policy", "daily_to_minute_synthesis_forbidden"), False),
        (("repair_policy", "repair_overlay_construction_allowed_in_this_candidate"), True),
        (("feature_missing_data_policy", "coverage_denominator"), 299),
        (("feature_missing_data_policy", "membership_interval_is_data_availability_bound"), True),
        (("feature_missing_data_policy", "incomplete_instrument_date_action"), "fill"),
        (("feature_missing_data_policy", "previous_close_fill_forbidden"), False),
        (("feature_missing_data_policy", "daily_frequency_substitution_forbidden"), False),
        (("feature_missing_data_policy", "synthetic_feature_row_forbidden"), False),
        (("feature_missing_data_policy", "skip_must_not_change_coverage_denominator"), False),
        (("root_cause_policy", "authoritative_missing_keyset_required"), False),
        (("root_cause_policy", "authoritative_missing_key_count"), 37),
        (("development_read_hard_end",), "2023-01-04"),
        (("test_start",), "2023-01-06"),
        (("test_access_locked",), False),
    ],
)
def test_universe_contract_mutations_fail_closed(path: tuple[str, ...], bad_value) -> None:
    contract = copy.deepcopy(CONTRACT)
    target = contract
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = bad_value
    with pytest.raises(RuntimeError, match=interval.STOP_LINEAGE):
        interval.validate_universe_contract(contract)


# --- HIGH: PIT source -> membership payload row-level proof ---

def test_membership_valid_300_component_pit_row_derivation_passes(tmp_path: Path) -> None:
    runtime = make_membership_runtime(tmp_path)
    result = validate_membership(runtime)
    assert result["status"] == "PASS"
    assert result["csi300_unique_component_count"] == 300
    assert result["matched_component_count"] == 300
    assert result["pit_membership_payload_sha256"] == interval.sha256_json(runtime["evidence"]["pit_membership_payload"])


@pytest.mark.parametrize("count", [1, 299, 301])
def test_membership_csi300_must_be_exactly_300_unique_components(tmp_path: Path, count: int) -> None:
    runtime = make_membership_runtime(tmp_path)
    rows = runtime["rows"][:count] if count <= 300 else runtime["rows"] + [("SZ399999", "2020-01-01", "2026-07-31")]
    write_csi300(runtime["csi"], rows)
    runtime["evidence"]["csi300_file_sha256"] = interval.sha256_file(runtime["csi"])
    rewrite_membership_evidence(runtime)
    with pytest.raises(RuntimeError, match=interval.STOP_INTERVAL):
        validate_membership(runtime)


def test_membership_duplicate_csi300_instrument_stops_even_with_updated_file_hash(tmp_path: Path) -> None:
    runtime = make_membership_runtime(tmp_path)
    rows = list(runtime["rows"])
    rows[-1] = (rows[0][0], rows[-1][1], rows[-1][2])
    write_csi300(runtime["csi"], rows)
    runtime["evidence"]["csi300_file_sha256"] = interval.sha256_file(runtime["csi"])
    rewrite_membership_evidence(runtime)
    with pytest.raises(RuntimeError, match=interval.STOP_INTERVAL):
        validate_membership(runtime)


def test_membership_unrelated_pit_content_stops_even_when_all_hashes_are_refreshed(tmp_path: Path) -> None:
    runtime = make_membership_runtime(tmp_path)
    unrelated = [(f"ZZ{i:06d}", "2020-01-01", "2026-07-31") for i in range(300)]
    write_pit(runtime["pit"], unrelated)
    refresh_membership_hashes(runtime)
    with pytest.raises(RuntimeError, match=interval.STOP_INTERVAL):
        validate_membership(runtime)


def test_membership_pit_row_date_mismatch_stops(tmp_path: Path) -> None:
    runtime = make_membership_runtime(tmp_path)
    pit_rows = list(runtime["rows"])
    pit_rows[0] = (pit_rows[0][0], "2025-02-18", pit_rows[0][2])
    write_pit(runtime["pit"], pit_rows)
    refresh_membership_hashes(runtime)
    with pytest.raises(RuntimeError, match=interval.STOP_INTERVAL):
        validate_membership(runtime)


def test_membership_duplicate_pit_row_stops(tmp_path: Path) -> None:
    runtime = make_membership_runtime(tmp_path)
    write_pit(runtime["pit"], runtime["rows"] + [runtime["rows"][0]])
    refresh_membership_hashes(runtime)
    with pytest.raises(RuntimeError, match=interval.STOP_INTERVAL):
        validate_membership(runtime)


def test_membership_self_declared_payload_cannot_override_source_derived_rows(tmp_path: Path) -> None:
    runtime = make_membership_runtime(tmp_path)
    forged = copy.deepcopy(runtime["evidence"]["pit_membership_payload"])
    forged["rows"][0][1] = "1999-01-01"
    forged["rows_sha256"] = interval.sha256_json(forged["rows"])
    runtime["evidence"]["pit_membership_payload"] = forged
    runtime["evidence"]["pit_membership_payload_sha256"] = interval.sha256_json(forged)
    rewrite_membership_evidence(runtime)
    with pytest.raises(RuntimeError, match=interval.STOP_INTERVAL):
        validate_membership(runtime)


def test_membership_missing_real_runtime_input_stops(tmp_path: Path) -> None:
    runtime = make_membership_runtime(tmp_path)
    with pytest.raises(RuntimeError, match=interval.STOP_INTERVAL):
        interval.validate_membership_evidence(
            runtime["evidence"], contract=CONTRACT,
            membership_evidence_file=runtime["evidence_file"],
            csi300_file=None,
            pit_membership_source=runtime["pit"],
            lineage_source_tree_root=runtime["tree"],
        )


# --- MEDIUM2: authoritative 38-keyset binding ---

def test_authoritative_missing_keyset_validates_real_hash_count_and_unique_keys(tmp_path: Path) -> None:
    runtime = make_authoritative_runtime(tmp_path)
    result = interval.validate_authoritative_missing_keyset(runtime["keyset"], runtime["manifest"])
    assert result["status"] == "PASS"
    assert result["key_count"] == 38
    assert result["keys"] == authoritative_keys()


def test_authoritative_missing_keyset_37_rows_stops_even_if_manifest_says_37(tmp_path: Path) -> None:
    runtime = make_authoritative_runtime(tmp_path)
    lines = runtime["keyset"].read_text(encoding="utf-8").splitlines()
    runtime["keyset"].write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    runtime["manifest_payload"]["key_count"] = 37
    runtime["manifest_payload"]["keyset_sha256"] = interval.sha256_file(runtime["keyset"])
    runtime["manifest"].write_text(json.dumps(runtime["manifest_payload"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match=interval.STOP_KEYSET):
        interval.validate_authoritative_missing_keyset(runtime["keyset"], runtime["manifest"])


def test_authoritative_missing_keyset_duplicate_and_hash_mismatch_stop(tmp_path: Path) -> None:
    runtime = make_authoritative_runtime(tmp_path / "dup")
    lines = runtime["keyset"].read_text(encoding="utf-8").splitlines()
    lines[-1] = lines[-2]
    runtime["keyset"].write_text("\n".join(lines) + "\n", encoding="utf-8")
    runtime["manifest_payload"]["keyset_sha256"] = interval.sha256_file(runtime["keyset"])
    runtime["manifest"].write_text(json.dumps(runtime["manifest_payload"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match=interval.STOP_KEYSET):
        interval.validate_authoritative_missing_keyset(runtime["keyset"], runtime["manifest"])

    runtime = make_authoritative_runtime(tmp_path / "hash")
    runtime["manifest_payload"]["keyset_sha256"] = "0" * 64
    runtime["manifest"].write_text(json.dumps(runtime["manifest_payload"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match=interval.STOP_KEYSET):
        interval.validate_authoritative_missing_keyset(runtime["keyset"], runtime["manifest"])


@pytest.mark.parametrize("mutation", ["missing", "extra", "unknown"])
def test_root_cause_rows_must_equal_authoritative_38_keyset(tmp_path: Path, mutation: str) -> None:
    auth = make_authoritative_runtime(tmp_path)
    validated = interval.validate_authoritative_missing_keyset(auth["keyset"], auth["manifest"])
    rows = reported_38_fixture()
    if mutation == "missing":
        rows = rows[:-1]
    elif mutation == "extra":
        rows = rows + [{
            "instrument": "EXTRA999", "date": "2022-12-01", "static_active_on_date": False,
            "daily_traded": False, "minute_row_count": 0, "minute_finite_ohlcva_rows": 0,
        }]
    else:
        rows = list(rows)
        rows[-1] = {**rows[-1], "instrument": "UNKNOWN999"}
    with pytest.raises(RuntimeError, match=interval.STOP_KEYSET):
        interval.audit_root_cause_records(
            rows, membership_semantics_proven=False, authoritative_missing_keys=validated["keys"]
        )


def test_root_cause_38_classification_remains_16_2_20_and_denominator_300() -> None:
    keys = authoritative_keys()
    report = interval.audit_root_cause_records(
        reported_38_fixture(), membership_semantics_proven=False, authoritative_missing_keys=keys
    )
    assert report["status"] == "BLOCKED"
    assert report["stop_code"] == interval.STOP_INTERVAL
    assert report["coverage_denominator"] == 300
    assert report["authoritative_missing_key_count"] == 38
    assert report["counts"] == {
        "NOT_ACTIVE_ON_DATE": 16,
        "INSTRUMENT_METADATA_CONTRADICTION": 2,
        "MINUTE_ALL_NONFINITE_BUT_DAILY_TRADED": 20,
    }


def test_proven_membership_only_reclassifies_two_metadata_rows() -> None:
    report = interval.audit_root_cause_records(
        reported_38_fixture(), membership_semantics_proven=True, authoritative_missing_keys=authoritative_keys()
    )
    assert report["status"] == "PASS"
    assert report["coverage_denominator"] == 300
    assert report["counts"] == {
        "NOT_ACTIVE_ON_DATE": 16,
        "TRADED_BEFORE_CSI300_MEMBERSHIP": 2,
        "MINUTE_ALL_NONFINITE_BUT_DAILY_TRADED": 20,
    }


# --- MEDIUM1: real independence evidence + source-tree row lineage ---

def test_repair_complete_bound_evidence_passes_evidence_only_and_never_authorizes_construction(tmp_path: Path) -> None:
    runtime = make_repair_runtime(tmp_path)
    result = validate_repair(runtime)
    assert result["status"] == "PASS_EVIDENCE_ONLY"
    assert result["construction_authorized"] is False
    assert result["coverage_denominator"] == 300
    assert result["source_rows_semantic_sha256"] == result["parent_selected_rows_semantic_sha256"]


def test_repair_independence_evidence_file_is_mandatory_and_hash_bound(tmp_path: Path) -> None:
    runtime = make_repair_runtime(tmp_path / "missing")
    with pytest.raises(RuntimeError, match=repair.STOP_HASH):
        repair.validate_repair_evidence(
            runtime["evidence"], source_tree_root=runtime["source_tree"], source_rows_file=runtime["source_rows"],
            independence_evidence_file=None, builder_file=runtime["builder"], config_file=runtime["config"],
            output_file=runtime["output"],
        )

    runtime = make_repair_runtime(tmp_path / "tamper")
    runtime["independence"].write_text("{}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match=repair.STOP_HASH):
        validate_repair(runtime)


def test_repair_independence_evidence_must_prove_distinct_real_1m_source(tmp_path: Path) -> None:
    runtime = make_repair_runtime(tmp_path)
    payload = json.loads(runtime["independence"].read_text(encoding="utf-8"))
    payload["source_independent"] = False
    runtime["independence"].write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    refresh_repair_tree_hashes(runtime)
    with pytest.raises(RuntimeError, match=repair.STOP_NOT_INDEPENDENT):
        validate_repair(runtime)


def test_repair_source_rows_must_be_actual_bound_tree_member(tmp_path: Path) -> None:
    runtime = make_repair_runtime(tmp_path)
    external = tmp_path / "external_rows.csv"
    shutil.copy2(runtime["source_rows"], external)
    with pytest.raises(RuntimeError, match=repair.STOP_LINEAGE):
        repair.validate_repair_evidence(
            runtime["evidence"], source_tree_root=runtime["source_tree"], source_rows_file=external,
            independence_evidence_file=runtime["independence"], builder_file=runtime["builder"],
            config_file=runtime["config"], output_file=runtime["output"],
        )


def test_repair_arbitrary_225_rows_plus_tree_cannot_pass_parent_lineage(tmp_path: Path) -> None:
    runtime = make_repair_runtime(tmp_path)
    rows = target_minute_rows()
    rows[0]["close"] = float(rows[0]["close"]) + 9.0
    write_minute_csv(runtime["source_rows"], rows)
    refresh_repair_tree_hashes(runtime)
    with pytest.raises(RuntimeError, match=repair.STOP_LINEAGE):
        validate_repair(runtime)


def test_repair_parent_tamper_with_refreshed_hashes_still_fails_rowset_derivation(tmp_path: Path) -> None:
    runtime = make_repair_runtime(tmp_path)
    _, parent_rows = repair._read_csv_semantic_rows(runtime["parent"])
    parent_rows[0]["close"] = float(parent_rows[0]["close"]) + 3.0
    write_minute_csv(runtime["parent"], parent_rows)
    refresh_repair_tree_hashes(runtime)
    with pytest.raises(RuntimeError, match=repair.STOP_LINEAGE):
        validate_repair(runtime)


def _mutate_both_rowsets(runtime: dict, mode: str) -> None:
    _, parent_rows = repair._read_csv_semantic_rows(runtime["parent"])
    _, rows = repair._read_csv_semantic_rows(runtime["source_rows"])
    target_parent = [r for r in parent_rows if str(r["instrument"]).upper() == "SH600000"]
    extras = [r for r in parent_rows if str(r["instrument"]).upper() != "SH600000"]
    if mode == "missing":
        rows = rows[:-1]
        target_parent = target_parent[:-1]
    elif mode == "duplicate":
        rows = rows + [dict(rows[-1])]
        target_parent = target_parent + [dict(target_parent[-1])]
    elif mode == "nan":
        rows[0]["close"] = "nan"
        target_parent[0]["close"] = "nan"
    write_minute_csv(runtime["source_rows"], rows)
    write_minute_csv(runtime["parent"], target_parent + extras)
    refresh_repair_tree_hashes(runtime)


@pytest.mark.parametrize(
    ("mode", "stop"),
    [("missing", repair.STOP_INCOMPLETE), ("duplicate", repair.STOP_DUPLICATE), ("nan", repair.STOP_NONFINITE)],
)
def test_repair_bound_rowset_integrity_failures_stop(tmp_path: Path, mode: str, stop: str) -> None:
    runtime = make_repair_runtime(tmp_path)
    _mutate_both_rowsets(runtime, mode)
    with pytest.raises(RuntimeError, match=stop):
        validate_repair(runtime)


def test_repair_daily_to_minute_denominator_and_test_locks_remain(tmp_path: Path) -> None:
    runtime = make_repair_runtime(tmp_path / "daily")
    runtime["evidence"]["source_frequency"] = "day"
    with pytest.raises(RuntimeError, match=repair.STOP_DAILY):
        validate_repair(runtime)

    runtime = make_repair_runtime(tmp_path / "denom")
    runtime["evidence"]["coverage_denominator"] = 299
    with pytest.raises(RuntimeError, match=repair.STOP_DENOMINATOR):
        validate_repair(runtime)

    runtime = make_repair_runtime(tmp_path / "test")
    runtime["evidence"]["date"] = "2023-01-05"
    with pytest.raises(RuntimeError, match=repair.STOP_TEST):
        validate_repair(runtime)


def test_repair_builder_config_output_hash_mismatch_still_stops(tmp_path: Path) -> None:
    runtime = make_repair_runtime(tmp_path)
    runtime["evidence"]["builder_sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match=repair.STOP_HASH):
        validate_repair(runtime)


# --- CLI fail-close; no Qlib reads ---

def test_interval_cli_without_real_membership_files_fails_before_output(tmp_path: Path, monkeypatch) -> None:
    contract_path = tmp_path / "contract.json"
    contract_path.write_text(json.dumps(CONTRACT), encoding="utf-8")
    output = tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", [
        "audit_csi300_interval_semantics.py", "--universe-contract", str(contract_path), "--output", str(output)
    ])
    with pytest.raises(RuntimeError, match=interval.STOP_INTERVAL):
        interval.main()
    assert not output.exists()


def test_repair_cli_without_independence_evidence_file_fails_before_output(tmp_path: Path, monkeypatch) -> None:
    runtime = make_repair_runtime(tmp_path)
    evidence_path = tmp_path / "repair_evidence.json"
    evidence_path.write_text(json.dumps(runtime["evidence"]), encoding="utf-8")
    output = tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", [
        "validate_model_b_repair_evidence.py",
        "--evidence", str(evidence_path),
        "--source-tree-root", str(runtime["source_tree"]),
        "--source-rows-file", str(runtime["source_rows"]),
        "--builder-file", str(runtime["builder"]),
        "--config-file", str(runtime["config"]),
        "--output-file", str(runtime["output"]),
        "--output", str(output),
    ])
    with pytest.raises(RuntimeError, match=repair.STOP_HASH):
        repair.main()
    assert not output.exists()
