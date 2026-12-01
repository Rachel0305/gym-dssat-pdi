# 004_20：YC WGEN SRAD低尾与天气变量联合分布诊断

## 目标

只用已有的 2004–2013 fitting weather、冻结 CNYC.CLI、004_17 verified canonical archive、004_18A 官方 Observed weather读取方法及 004_19 结果，判断低 SRAD 缺口是单日极值、持续低尾、fitting basis、WGEN边际压缩或变量联合关系问题。

## 边界

- 不运行 WGEN、DSSAT、PPO；不加载 checkpoint；不生成天气；不改 CLI、fitting CSV、004_17 archive 或 004_19结果。
- 不用 Observed 2014–2023 拟合/优化任何 correction 参数。Observed 只用于域覆盖诊断。
- 不扩池、不重训、不 commit、不 push。
- 只新增本任务 prompt、runner、results 与中文报告。

## 冻结数据与对齐

- fitting：`results/yc_weather_gapfill_finalize/yc_wgen_fitting_weather_2004_2013.csv`，必须核验 SHA256 `4B8FFE9E881D0A0743921B78B9C0E0EBFB1D2D645C5AA9737948B2B088ED7B34`。
- CLI：`results/yc_wgen_cli_pilot/003_06_05_02/final/CNYC.CLI`，必须核验 SHA256 `65CF134600A5881706A5D435E1A09B276ED92A21FA5ABE2E18AAF63AF1E3A929`。
- WGEN：004_17 `weather_archive_manifest_verified.csv` 指向的 canonical daily CSV；核验 manifest 与每个文件 SHA。EXACT78为主分析，FULL80含 provisional seeds 1003/1036，仅敏感性；held-out 1081–1100独立描述。
- Observed：复用 `src/run_004_18A_yc_weather_summary_for_reporting.py` 的 `observed_rows()` 和 `season_window()`，即 seed5 evaluation trace 的最大 DAP、原始 observed WTH、FileX treatment-1 PDATE流程。
- canonical WGEN DATE 若来自 runtime fallback，不当作真实天气月份；月匹配使用 manifest `season_start + DAP`。fitting 无可靠 DAP时不伪造DAP，仅作整年/日历月份和同月比较。

## 方法

1. QA 单位、日期、缺失、`-99` sentinel、零值、负值；零 SRAD保留为有效观测，`-99`仅作为明确 sentinel 报告并排除于分布统计，其他负值不得静默删除。
2. 对每个 realization/year和DAP阶段计算 SRAD min、P0.5/P1/P2.5/P5/P10/median/mean；SRAD<3/4/5/6天数；低于 fitting全期P1/P5天数；连续低辐射长度/事件数；滚动3/5/7日均值最小值。
3. fitting阈值只由 2004–2013 fitting weather计算。并以历月分别对比低尾，避免把冬季与作物季混为一谈。
4. 分析固定雨量分箱内的 SRAD分布、wet/dry条件分布、Spearman相关、低SRAD事件的温度特征及低SRAD天气类型。完整daily joint统计用于CSV；绘图抽样只影响散点展示。
5. 持续低尾判定预先规定：`srad_min`之外，至少两个非min指标在Observed至少6/10年低于EXACT78支持（低SRAD日数使用高于支持上界），且held-out出现同方向支持缺口，才称 `PERSISTENT_LOW_TAIL_DEFICIT`。否则按 `ISOLATED_MINIMUM_ONLY` 或 `INSUFFICIENT`。
6. 变量联合关系使用预先固定的描述性筛查阈值：Spearman差异绝对值≥0.20，或低SRAD wet-day占比差异≥15个百分点，或至少两个有足够样本的雨量分箱SRAD P5相差≥20%。这些是诊断筛查线，不是显著性检验。

## 交付

Runner：`src/run_004_20_yc_wgen_srad_tail_joint_diagnosis.py`

Results：`results/yc_random_weather_ppo/004_20_yc_wgen_srad_tail_joint_diagnosis/`

Report：`docs/yc_random_weather_004_20_wgen_srad_tail_joint_diagnosis.md`

生成QA、极值事件、per-realization/stage tail、fitting-vs-generated、monthly tail、rain/SRAD与temperature联合、天气类型、secondary rainfall CSV、参数链说明、decision JSON及9张诊断图。运行结束后停止，不启动004_21。
