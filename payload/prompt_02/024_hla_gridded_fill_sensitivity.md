# 024 HLA GPCC/CPC 格点参考缺口填补敏感性审计

## 0. 任务目标

本任务只针对 **HLA（海伦）**。

023 已确认：
- HLA 2013 当前仍有 111 个 unresolved 降雨日；
- GPCC/CPC 只能作为区域参考，不是本站观测；
- HLA 2013 区域信号对 D222 为 `REGIONAL_PRODUCTS_PARTIALLY_SUPPORT_D222`；
- 因此允许设计一个隔离的 `gridded-reference gap-fill sensitivity`，用于判断不同格点参考方案对天气统计和 CLI 参数的影响。

本任务不是“恢复实测天气”，也不是正式天气替换。

核心目标：
1. 仅对 HLA 当前 111 个 unresolved RAIN 日期构造独立候选；
2. 原项目所有已有有效 RAIN、SRAD、TMAX、TMIN、日期全部保持不变；
3. 比较 GPCC / CPC 不同参考填补方案对年/月降水、雨日结构、极端事件和 DSSAT/WGEN 月参数的敏感性；
4. 只生成候选和审计结果；
5. 不运行 WGEN、DSSAT、PPO。

FQA 不属于本任务，禁止顺带处理 FQA。

## 1. 绝对边界

禁止：
- 覆盖任何现有 D222；
- 覆盖任何 WTH；
- 覆盖 weather_clean；
- 修改已有 012–023 审计结果；
- 将候选文件安装到 DSSAT runtime；
- 运行 WGEN；
- 运行 DSSAT；
- 运行 PPO；
- 自动决定正式采用某一个候选；
- 把格点填补描述成 observed recovery / 观测恢复。

固定表述：
`GRIDDED_REFERENCE_SENSITIVITY_ONLY`

所有新产物进入：
`results/hla_gridded_fill_sensitivity_024/`

报告：
`docs/hla_gridded_fill_sensitivity_024.md`

## 2. 输入来源

### 2.1 HLA 当前正式天气与缺口

优先读取当前冻结的 HLA 2004–2013 fitting weather / provenance artifact。

111 个 unresolved 日期优先从：
`results/hla_random_weather_8seed/014_isd50756_recovery/unresolved_dates_after_014.csv`

读取。

如果不存在，回退到最新确认包含同一 111 日期集合的正式 artifact。

必须验证：
- unresolved count = 111；
- 全部位于 2013；
- 当前对应 RAIN 仍为 unresolved；
- 其他已接受日期不得被候选覆盖。

### 2.2 023 提取结果

直接复用 023 已冻结的逐日提取，不重新下载产品：
`results/hl_fq_global_precip_023/hla_gpcc_daily_2011_2013.csv`
`results/hl_fq_global_precip_023/hla_cpc_daily_2011_2013.csv`

必要时读取：
`results/hl_fq_global_precip_023/input_provenance.json`
`results/hl_fq_global_precip_023/site_coordinates.json`

不得重新挑格点，继续使用 023 的 nearest-grid 主序列。

## 3. 候选方案

只对 111 个 unresolved RAIN 日期赋候选值。

所有非目标日期保持当前候选基线一致。

至少构造以下 5 个隔离方案。

### A. `GPCC_RAW`
目标日期：
`RAIN = GPCC nearest-grid precip`

不做强度校正。

### B. `CPC_RAW`
目标日期：
`RAIN = CPC nearest-grid precip`

不做强度校正。

### C. `GPCC_BIASCORR`

仅使用 HLA D222 明确数值日与 GPCC 的重叠日期估计强度校正。

规则：
1. D222 blank 不得当 0；
2. 只在同日期比较；
3. occurrence 不强行校正；
4. 强度校正只针对 product > 0 的目标日；
5. 不允许利用 111 个目标缺口的未知 D222 值。

优先计算逐月 robust intensity factor：

`factor_month = median(D222 / product)`

仅使用：
- D222 > 0
- product > 0
- 同一日期

若某月 paired wet days < 5：
回退到该产品 2011–2013 所有可比较 paired wet days 的全期 robust factor。

必须记录每月：
- paired wet count
- median ratio
- fallback 是否触发
- 最终 factor

不要为了接近既有年总量而优化 factor。

### D. `CPC_BIASCORR`

与 C 相同，仅换 CPC。

### E. `ENSEMBLE_BIASCORR`

使用 C 与 D 校正后的目标日值。

规则：
- 两产品都有有效值：算术平均；
- 仅一方有效：使用有效一方；
- 两方都缺测：保持 unresolved，并明确记录；
- 不使用 3×3 最大值；
- 不根据 D222 目标日选择更接近的一方。

## 4. trace / 负值 / 缺测

GPCC/CPC：
- 非有限值 → missing；
- 负降水 → 不自动截为 0，记录 QC violation 并停止该候选；
- 0 → 合法干日；
- 正值 → 合法格点参考值。

目标 111 天若某方案仍缺值：
不得偷填 0。

状态：
`UNRESOLVED_AFTER_GRID_REFERENCE`

## 5. 候选天气构造

分别生成：
- `hla_candidate_gpcc_raw_2004_2013.csv`
- `hla_candidate_cpc_raw_2004_2013.csv`
- `hla_candidate_gpcc_biascorr_2004_2013.csv`
- `hla_candidate_cpc_biascorr_2004_2013.csv`
- `hla_candidate_ensemble_biascorr_2004_2013.csv`

要求：
- 只修改 111 个目标 RAIN；
- 日期不变；
- SRAD 不变；
- TMAX 不变；
- TMIN 不变；
- 所有非目标 RAIN 不变；
- 不覆盖任何原始文件。

生成：
`candidate_integrity_check.json`

至少证明：
- target_dates = 111
- non_target_rain_changes = 0
- srad_changes = 0
- tmax_changes = 0
- tmin_changes = 0
- date_changes = 0

## 6. 填补值对照表

生成：
`fill_values_111_days.csv`

字段至少：
- date
- baseline_status
- gpcc_raw
- cpc_raw
- gpcc_factor
- cpc_factor
- gpcc_biascorr
- cpc_biascorr
- ensemble_biascorr
- gpcc_wet
- cpc_wet
- both_products_wet
- both_products_dry
- products_disagree_wetdry

统计：
- 各方案新增 wet days；
- 新增 dry days；
- GPCC/CPC 湿干一致日；
- 湿干分歧日；
- 两产品目标日值差异分布。

## 7. 年/月/事件统计敏感性

针对 5 个候选，计算 2004–2013 全训练期以及 2013 单年。

### 7.1 年尺度
- annual RAIN total
- wet-day count (`RAIN > 0`)
- wet-day count (`RAIN >= 1 mm`)
- max daily RAIN
- 95th percentile wet-day RAIN
- 99th percentile wet-day RAIN
- longest dry spell
- longest wet spell

### 7.2 月尺度
每月：
- total rainfall
- wet days
- mean wet-day intensity
- max daily rainfall
- longest dry spell

### 7.3 2013 关键事件

候选不得覆盖已有 D222 数值事件。

确认以下已有日期仍保持原值：
- 2013-07-30
- 2013-08-09
- 2013-08-12
- 2013-07-21

若目标日期包含 2013-08-21，则只比较 5 个格点参考候选在该日的填充值。

输出：
`weather_statistics_comparison.csv`
`monthly_rain_comparison.csv`

## 8. Bias correction 审计

生成：
`bias_correction_audit.csv`

分别对 GPCC/CPC 记录：
- month
- paired_numeric_days
- paired_wet_days
- median_ratio
- mean_ratio
- raw MAE
- corrected MAE
- raw RMSE
- corrected RMSE
- wet/dry agreement

注意：
bias correction 只用于产生敏感性候选。
即使 corrected MAE 变小，也不得称为“验证通过”或“恢复本站观测”。

## 9. DSSAT / WGEN 月参数影响

使用项目当前正式 CLI 参数计算函数，例如：
`scripts/build_dssat_cli.py:fit_monthly_statistics`

只计算参数，不生成或安装正式 CLI。

对 5 个候选计算月统计参数。

输出：
`cli_parameter_sensitivity.csv`

必须至少比较：
- RTOT
- RNUM
- ALPHA
- PDW
- 所有由 RAIN 影响的 WGEN 降水参数

非降水参数若输入完全未变，应验证其相同。

记录：
- absolute spread across 5 scenarios
- relative spread across 5 scenarios
- month of maximum spread

不得使用未经说明的“DSSAT 官方阈值”。

## 10. 场景一致性诊断

本任务不自动选“最佳候选”。

只回答：
1. GPCC_RAW 与 CPC_RAW 是否产生明显不同的年/月降水结构；
2. bias correction 是否大幅改变结果；
3. ensemble 是否位于两产品合理区间；
4. 不同候选是否导致 CLI 降水参数明显分叉；
5. HLA 后续 WGEN 是否对缺口填补方案高度敏感。

机器状态限定为：
- `SCENARIOS_RELATIVELY_CONVERGENT`
- `SCENARIOS_MATERIALLY_DIVERGENT`
- `INSUFFICIENT_FOR_CLASSIFICATION`

分类必须同时给出数值依据。

若无法建立有依据的自动阈值：
使用 `INSUFFICIENT_FOR_CLASSIFICATION`，把决定留给用户。

## 11. final_gate.json

输出：
`results/hla_gridded_fill_sensitivity_024/final_gate.json`

至少包含：

```json
{
  "task": "024",
  "site": "HLA",
  "purpose": "GRIDDED_REFERENCE_SENSITIVITY_ONLY",
  "existing_data_modified": false,
  "existing_wth_modified": false,
  "existing_results_modified": false,
  "cli_installed": false,
  "wgen_executed": false,
  "dssat_executed": false,
  "ppo_executed": false,
  "starting_unresolved_days": 111,
  "candidate_scenarios": [
    "GPCC_RAW",
    "CPC_RAW",
    "GPCC_BIASCORR",
    "CPC_BIASCORR",
    "ENSEMBLE_BIASCORR"
  ],
  "remaining_unresolved_by_scenario": {},
  "scenario_consistency_status": "",
  "formal_observation_recovery_claimed": false,
  "ready_for_user_review": true,
  "next_step": "USER_REVIEW_BEFORE_ANY_WGEN"
}
```

## 12. 中文报告

生成：
`docs/hla_gridded_fill_sensitivity_024.md`

必须明确回答：
1. 111 个缺口在 GPCC/CPC 中分别有多少湿日、干日；
2. 两产品对这些缺口的湿干判断一致程度；
3. raw 与 bias-corrected 的差异有多大；
4. 五个候选的 2013 年总降水、雨日数、极值分别是多少；
5. 2004–2013 WGEN/CLI 降水参数对候选方案是否敏感；
6. 哪些月份最敏感；
7. 是否存在某个候选明显偏离其他方案；
8. 是否值得进入下一步 WGEN-only sensitivity；
9. 为什么本任务仍不能称为“恢复 HLA 观测天气”。

## 13. Git

不要提交：
- GPCC/CPC 原始 NetCDF/gzip；
- 大型临时解压数据。

可提交：
- 024 prompt；
- 审计脚本；
- 小型候选 CSV；
- JSON；
- 中文报告。

未经用户明确确认不得 push。

建议 commit：
`weather: audit HLA gridded precipitation gap-fill sensitivity`

## 14. 停止条件

完成以下内容后立即停止：
- 5 个隔离候选；
- 111 天填补对照；
- 天气统计比较；
- CLI 参数敏感性；
- final gate；
- 中文报告。

禁止继续：
- 生成正式 CLI；
- 运行 WGEN；
- 运行 DSSAT；
- 训练 PPO；
- 覆盖 HLA 现有天气。

下一步必须由用户阅读 024 结果后决定。
