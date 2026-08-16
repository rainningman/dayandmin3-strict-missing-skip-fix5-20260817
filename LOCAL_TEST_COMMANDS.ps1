$PY = 'C:\Users\65007\anaconda3\envs\qlib_env\python.exe'
$env:PYTHONPATH = (Get-Location).Path

# fix5 可控纯测试；禁止 full_staging_fixture 与任何真实 Qlib 读取。
& $PY -m pytest -q -p no:cacheprovider `
  tests\test_model_b_15m_provider_candidate.py `
  -k 'out_of_scope_date_row or out_of_scope_instrument_row or local_bad_instrument_still_skips or duplicate_minute_skips_only or unexpected_minute_coordinate_skips_only or unassignable_schema_error or coverage_denominator_stays_300 or feature_eligibility_blocks_45bar or exact_15_real_bars'
if ($LASTEXITCODE -ne 0) { throw 'fix5 targeted tests failed' }

& $PY -m pytest -q -p no:cacheprovider tests\test_model_b_root_cause_semantics.py
if ($LASTEXITCODE -ne 0) { throw 'root-cause semantics tests failed' }

& $PY -m compileall -q tools tests
if ($LASTEXITCODE -ne 0) { throw 'compileall failed' }

& $PY tools\build_model_b_15m_provider_staging.py --help | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'builder --help failed' }
& $PY tools\audit_csi300_interval_semantics.py --help | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'interval audit --help failed' }
& $PY tools\validate_model_b_repair_evidence.py --help | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'repair validator --help failed' }

# 明确禁止：full_staging_fixture、真实 Qlib、full build、repair、materialize、publish、训练/Test/预测/回测。
