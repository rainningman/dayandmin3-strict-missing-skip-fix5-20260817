# DayAndMin3 Model-B strict missing-data skip fix5

## fix5 only

ChatGPT2 fix4 CONDITIONAL PASS 后的单点输入边界修复：

- `aggregate_day_frame()` 在按 requested day/universe 逐标的处理前，对 normalize 后的全部输入做 scope fail-close；
- 任一输入日期不是请求 day：`STOP_1M_TO_15M_SEMANTICS: OUT_OF_SCOPE_DATE`；
- 任一输入 instrument 不属于请求 universe：`STOP_1M_TO_15M_SEMANTICS: OUT_OF_SCOPE_INSTRUMENT`；
- 不允许通过先过滤当前 day/universe 静默丢弃越界行；
- 当前 day + universe 内可归属的 duplicate/unexpected/partial/NaN/Inf 仍只 `skipped_missing_data` 当前 `(instrument,date)`，其它标的不受影响；
- CSI300 固定300分母、T-2/T-1/T 每日15个 REAL bar、45/270+31=301、14:45 cutoff、no-fill、label/Test lock均不变。

## 运行边界

仅纯测试、compileall、CLI help、patch/manifest/ZIP 自检。

未执行：`full_staging_fixture`、真实 Qlib、full staging/build、repair、materialize、publish、Train/Valid/Test、预测、回测。
