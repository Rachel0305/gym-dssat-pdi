# 022 五站点最新版 CERN D222 与项目历史天气源只读版本审计

## 0. 任务目的

用户已重新从 CERN 当前数据库下载：

`人工大气观测降雨蒸发能见度日值.xls`

覆盖五个项目站点、时间范围约为 1998–2023。

本任务仅做 **只读审计与记录**，用于判断当前 CERN 官方 D222 快照与项目既有历史输入/旧版 D222/旧天气表之间是否存在版本差异，并重新核查 HLA、FQA 的既有 provenance 问题。

### 核心原则

**绝对禁止修改、覆盖、替换任何已经完成的项目数据、天气文件、训练结果或审计结果。**

本任务不得：

- 覆盖旧 D222；
- 覆盖 `weather_clean`；
- 覆盖任何 WTH；
- 修改 CLI；
- 修改配置；
- 修改训练/验证数据；
- 重新生成历史基线；
- 运行 WGEN；
- 运行 DSSAT；
- 运行 PPO；
- 因发现新版数据差异而自动回填旧实验。

只允许：

> 读取 → 比较 → 审计 → 记录。

---

# 1. 新版 D222 原始文件身份冻结

首先定位用户新下载的：

`人工大气观测降雨蒸发能见度日值.xls`

优先检查项目中用户实际保存的位置；如果存在多个同名文件，不得猜测，必须记录候选路径并选择最新下载的那个，说明依据。

对选中的文件记录：

- absolute path
- filename
- file size
- mtime
- SHA256
- workbook sheet names
- row/column count
- 数据起止年份
- 实际包含站点

输出：

`results/five_site_d222_version_audit_022/new_d222_snapshot_identity.json`

把本次文件定义为：

`CERN_D222_CURRENT_SNAPSHOT_2026_10_07`

仅作为审计快照，不替代旧文件。

---

# 2. 五站点映射

项目目标站点：

- HLA = HL = 海伦
- FQA = FQ = 封丘
- YCA = YC = 禹城
- SYA = SY = 沈阳
- LCA = LC = 栾城

从新版 D222 内部字段自动确认：

- 生态站代码
- 站名
- 日期字段
- 降水字段
- 缺测表达
- 单位

不得仅凭文件名或既有记忆硬编码字段。

生成：

`results/five_site_d222_version_audit_022/site_mapping.csv`

字段至少：

- project_site
- d222_site_code
- station_name
- first_date
- last_date
- total_rows
- rain_field
- missing_encoding
- notes

---

# 3. 只读寻找项目既有历史来源

自动定位项目中与五站点相关的既有来源，包括但不限于：

- 旧版 D222 文件；
- `HLLCYCFQ降雨数据.xls`；
- 既有 cleaned weather；
- 既有 WTH；
- 前序 provenance 审计产生的逐日 source table；
- 008–021 相关 results/docs。

原则：

1. 只读；
2. 不移动；
3. 不改名；
4. 不重新生成；
5. 不把 processed WTH 自动当作原始观测。

对每个输入记录：

- path
- SHA256（可行时）
- role
- raw/derived classification
- station
- period

输出：

`results/five_site_d222_version_audit_022/existing_source_inventory.csv`

---

# 4. 新版 D222 内部完整性审计

对五站分别统计 1998–2023：

- 每年应有天数；
- 实际记录数；
- 日期缺口；
- duplicate dates；
- numeric rain days；
- explicit zero days；
- blank/missing days；
- negative/非法值；
- annual numeric subtotal；
- annual maximum daily rainfall；
- maximum rainfall date。

注意：

- blank ≠ 0；
- explicit numeric 0 才能判定 dry day；
- 不对缺测进行任何填补。

输出：

`results/five_site_d222_version_audit_022/current_d222_yearly_qc.csv`

和：

`results/five_site_d222_version_audit_022/current_d222_daily_normalized.csv`

`current_d222_daily_normalized.csv` 仅作为审计派生表，不得安装到天气目录。

---

# 5. 新版 vs 旧版 D222 / 原始项目源逐日版本比较

对每个站点，在双方日期都存在时逐日比较。

按日期分类：

- `EXACT_NUMERIC_MATCH`
- `NUMERIC_CHANGED`
- `OLD_MISSING_NEW_NUMERIC`
- `OLD_NUMERIC_NEW_MISSING`
- `BOTH_MISSING`
- `OLD_ZERO_NEW_NONZERO`
- `OLD_NONZERO_NEW_ZERO`
- `DATE_ONLY_IN_NEW`
- `DATE_ONLY_IN_OLD`

对 numeric changed 记录：

- old value
- new value
- absolute difference
- relative difference（old != 0 时）

输出：

`results/five_site_d222_version_audit_022/d222_version_daily_diff.csv`

和站点/年度摘要：

`results/five_site_d222_version_audit_022/d222_version_summary.csv`

必须明确：

> 如果旧版 D222 与新版 D222 完全相同，则记录为版本稳定，不得把同一来源链描述为独立验证。

---

# 6. HLA 一级重点审计

HLA 当前正式背景：

- 2004–2013 fitting period；
- 014/021 后，2013 仍有 111 个 unresolved rainfall days；
- 021 ISD-Lite 未恢复任何完整本地日总量；
- 当前 2013 已选来源 subtotal 曾达到 1149.8 mm，气候 sanity 为 suspicious。

本任务必须回答：

## 6.1 新版 D222 是否仍有原 111 天缺口？

读取 014/021 当前正式 unresolved date list。

逐日检查新版 D222：

- 是否 blank；
- 是否 numeric 0；
- 是否 numeric > 0；
- 是否日期不存在。

输出：

`results/five_site_d222_version_audit_022/hla_111_day_recheck.csv`

统计：

- previous unresolved = 111
- still missing in current D222
- newly numeric in current D222
- newly explicit zero in current D222
- remaining unresolved

## 6.2 HLA 2013 异常值版本核查

至少检查：

- 2013-07-30
- 2013-07-21
- 2013-08-09
- 2013-08-12
- 2013-08-21

比较：

- 项目旧 D222
- 当前 D222
- 前序已记录的 selected source

只做版本审计，不重新判定/替换当前天气链。

## 6.3 HLA 结论

输出：

- `HLA_CURRENT_D222_HAS_NEW_INFORMATION = TRUE/FALSE`
- `HLA_111_GAPS_CHANGED = TRUE/FALSE`
- `HLA_D222_VERSION_STABLE = TRUE/FALSE`
- `HLA_EXISTING_PROVENANCE_STATUS_UNCHANGED = TRUE/FALSE`

即使发现新版值，也不得自动恢复 010；只提出后续独立任务建议。

---

# 7. FQA 一级重点审计

FQA 当前正式背景：

- fitting period 为 2005–2013；
- CERN D222 与项目旧 `HLLCYCFQ降雨数据.xls` 属于同一观测链，不能互证；
- 2011–2013 降水量级曾被标记 suspicious but unresolved；
- 021 ISD-Lite 最近合理候选仍远，未解除 blocker。

本任务重点核查当前 CERN D222 是否仍记录此前极端值。

至少检查：

- 2011 年 annual numeric subtotal
- 2012 年 annual numeric subtotal
- 2013 年 annual numeric subtotal
- 2012-09-02
- 2013-05-26
- 2013 既有 unresolved/missing dates

前序已记录的关键旧值包括：

- 2011 ≈ 1614.4 mm
- 2012 ≈ 1378.2 mm
- 2013 ≈ 1144.4 mm
- 2012-09-02 = 240.0 mm
- 2013-05-26 = 204.0 mm

这些只是“待核对旧结果”，不得硬编码为新版事实。

输出：

`results/five_site_d222_version_audit_022/fqa_2011_2013_recheck.csv`

必须回答：

- 新版 D222 是否仍保存这些极端值；
- 年度总量是否变化；
- 空白位置是否变化；
- 如果一致，说明这些异常并非项目本地转录错误，而是当前 CERN D222 快照本身仍如此记录；
- 但一致性不能证明其气候学正确，也不能把 CERN 同源旧表作为独立验证。

状态：

- `FQA_CURRENT_D222_HAS_NEW_INFORMATION = TRUE/FALSE`
- `FQA_EXTREME_VALUES_VERSION_STABLE = TRUE/FALSE`
- `FQA_MISSING_PATTERN_CHANGED = TRUE/FALSE`
- `FQA_EXISTING_PROVENANCE_STATUS_UNCHANGED = TRUE/FALSE`

不得因新版仍保留极端值而自动解除 FQA blocker。

---

# 8. YCA / SYA / LCA 二级审计

YC、SY、LC 不要求本任务重做天气方法学，只检查新版 D222 是否与当前项目历史源存在版本变化。

分别统计：

- fitting period 内 numeric changed count；
- old missing -> new numeric；
- old numeric -> new missing；
- annual rainfall difference；
- maximum daily event difference。

特别注意：

- SY/LC 当前另有独立天气增强/冻结支线；
- 本任务发现差异也不得修改已冻结结果；
- 只记录是否存在潜在版本差异以及是否值得单独复核。

输出：

`results/five_site_d222_version_audit_022/yca_version_audit.csv`

`results/five_site_d222_version_audit_022/sya_version_audit.csv`

`results/five_site_d222_version_audit_022/lca_version_audit.csv`

---

# 9. 严格区分“来源版本变化”与“实验有效性”

本任务不得做以下逻辑跳跃：

### 错误逻辑 A

`新版 D222 与旧版一致 -> 数据一定正确`

不允许。

正确解释：

> 只能证明项目早期保存的数据与当前 CERN D222 产品版本一致/稳定，降低了本地转录或旧下载版本错误的可能性。

### 错误逻辑 B

`新版 D222 与旧版不同 -> 旧实验全部无效`

不允许。

正确解释：

> 先记录变化位置、规模、变量、年份，再单独判断是否需要做影响评估。本任务不得重跑任何实验。

### 错误逻辑 C

`D222 与 HLLCYCFQ 表一致 -> 两份独立证据互证`

不允许。

两者已知可能属于同一观测链。

---

# 10. 五站总览表

生成：

`results/five_site_d222_version_audit_022/five_site_version_overview.csv`

字段至少：

- site
- fitting_period
- current_d222_coverage
- compared_old_source
- exact_match_days
- changed_numeric_days
- old_missing_new_numeric_days
- old_numeric_new_missing_days
- key_issue_changed
- current_experiment_modified
- recommendation

其中：

`current_experiment_modified` 必须全部为：

`FALSE`

---

# 11. 最终机器门禁

生成：

`results/five_site_d222_version_audit_022/final_gate.json`

至少包含：

```json
{
  "task": "022",
  "audit_only": true,
  "existing_data_modified": false,
  "existing_wth_modified": false,
  "existing_results_modified": false,
  "wgen_executed": false,
  "dssat_executed": false,
  "ppo_executed": false,
  "HLA": {
    "current_d222_has_new_information": null,
    "gaps_111_changed": null,
    "d222_version_stable": null,
    "existing_provenance_status_unchanged": null
  },
  "FQA": {
    "current_d222_has_new_information": null,
    "extreme_values_version_stable": null,
    "missing_pattern_changed": null,
    "existing_provenance_status_unchanged": null
  },
  "YCA": {
    "version_change_detected": null
  },
  "SYA": {
    "version_change_detected": null
  },
  "LCA": {
    "version_change_detected": null
  },
  "next_step": "RECORD_ONLY_NO_AUTOMATIC_REPROCESSING"
}
```

---

# 12. 中文报告

生成：

`docs/five_site_d222_version_audit_022.md`

报告必须回答：

1. 本次新下载 D222 文件的身份、时间和哈希；
2. 五站是否都包含在文件中；
3. 当前 D222 与项目旧来源整体是否一致；
4. HLA 111 天是否有任何变化；
5. HLA 2013 关键大雨值是否变化；
6. FQA 2011–2013 年总量是否变化；
7. FQA 240 mm / 204 mm 极端事件是否仍存在；
8. YC、SY、LC 是否检测到版本变化；
9. 哪些变化仅是 provenance 记录问题；
10. 哪些变化值得未来另开任务做影响评估；
11. 明确声明本任务没有修改任何既有数据或实验结果。

最终报告应区分：

- `版本稳定`
- `版本发生变化但仅记录`
- `值得未来单独复核`

不得在本任务中自动修正。

---

# 13. Git 与文件边界

允许提交：

- 022 prompt；
- 审计脚本；
- 小型 CSV/JSON 审计结果；
- 中文报告。

不要提交：

- 用户新下载的原始 `.xls` 大文件（除非仓库原本明确管理此类原始数据且用户另行确认）；
- 任何复制出来的原始数据副本；
- 被修改的历史 WTH/cleaned weather。

未经用户明确确认：

**不得 push。**

建议 commit message：

`weather: audit current CERN D222 snapshot against historical five-site sources`

---

# 14. 停止条件

完成：

- 五站版本比较；
- HLA/FQA 专项复核；
- 审计记录；
- machine-readable gate；
- 中文报告。

然后立即停止。

即使发现新版数据能够补 HLA 缺口或修改 FQA 极端值，也不得自动进入：

- 数据替换；
- weather fitting；
- CLI；
- WGEN；
- DSSAT；
- PPO；
- 旧实验重跑。

后续任何处理必须由新的独立任务明确授权。
