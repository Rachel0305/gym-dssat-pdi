# 五站 CERN D222 候选快照版本审计（022）

## 执行结论

本次只读审计没有找到项目内可确认覆盖五站的当前 D222 快照。唯一文件名后缀匹配候选是 `my_data/SYCS人工大气观测降雨蒸发能见度日值.xls`，但工作簿实际站点代码只有 `CSA, SYA`；五个目标站中仅 `SYA` 出现，`HLA/FQA/YCA/LCA` 均缺席。因此任务状态为 **BLOCKED_INCOMPLETE_CURRENT_SNAPSHOT**：下文的缺站结果表示“无法比较”，不表示新版沿用旧值或仍为空。

未修改任何既有天气数据、原始文件、WTH、训练/评估结果或既有审计文件；未运行 WGEN、DSSAT 或 PPO。所有 `current_experiment_modified` 均为 `FALSE`。

## 候选文件身份与字段

| 项目 | 记录 |
|---|---|
| 路径 | `C:\Users\DELL\gym_workspace\gym_dssat_pdi_bingo\gym-dssat-pdi\my_data\SYCS人工大气观测降雨蒸发能见度日值.xls` |
| 文件名 | `SYCS人工大气观测降雨蒸发能见度日值.xls` |
| 文件大小 | 3,769,856 bytes |
| mtime（UTC） | 2026-04-01T09:31:44.612799+00:00 |
| SHA-256 | `359dae045b5508e7dcaf65779b5fb7e73f43d32540a0d313881f3d1f5f4baef3` |
| 工作簿 | Sheet0，18,261 条数据行，13 列 |
| 文件内日期范围 | 1998-01-01 至 2023-12-31 |
| 文件内站点代码 | CSA, SYA |
| 目标站覆盖 | 1/5：SYA |
| 雨量字段 | `20-20合计(mm)`，单位 mm |
| 缺测表达 | 空字符串/空白单元格；未当作 0 |

工作簿没有单独的站名字段。`SYA` 到“沈阳”的对应关系来自项目站点映射；没有把这称为工作簿内部的站名确认。mtime 记录的是文件系统时间，不能证明下载时间；它为 2026-04-01，早于本次审计日期。另有旧 D222 原件 `data/external/cern_d222/raw/excel.xls`（009 审计所用）及旧本地表，但它们不能补成同一份当前五站快照。

## 当前候选内部 QC

候选文件中 `SYA` 有 8,765 行：1998 年与 2001–2023 年有日期行，1999–2000 年没有日期行；无重复日期。全期可解析数值 1,239 天（含显式 0 共 59 天），空白 7,526 天，负值 0，非法值 0；数值小计 13,327.8 mm，最大日值 102.0 mm（2012-08-04）。上述小计只加总明示数值，所有空白保持缺测。其他四个目标站在此候选中没有行，不能将其记为 26 年空白观测。

## 五站逐站结论

| 站点 | 候选覆盖 | 本次可得结论 | 建议 |
|---|---|---|---|
| HLA | 不存在 | 111 天旧 unresolved 清单均无法在候选中核查；关键 2013 值也没有新版站点记录 | 提供含 HLA 的当前快照后重审；014/021 的 `PARTIAL` 状态保持 |
| FQA | 不存在 | 2011–2013 新版总量、空白格局及 240/204 mm 事件均无法复核；既有 157 天清单不变 | 提供含 FQA 的当前快照后重审；blocker 不自动解除 |
| YCA | 不存在 | 没有当前候选行，版本变化不可判断 | 完整快照到位后单独复核 |
| SYA | 存在 | 1,239 个候选数值与清洗天气表对应值全数相同；清洗表另有 7,161 个数值落在候选空白日，属于派生填充值对比，不能证明原始 D222 版本变化 | 需要旧的同站 raw D222 才能判版本稳定/变化 |
| LCA | 不存在 | 没有当前候选行，版本变化不可判断 | 完整快照到位后单独复核 |

### HLA 专项

014/021 冻结的 111 天 unresolved 清单已逐行输出到 `hla_111_day_recheck.csv`。本候选不含 `HLA`，所以可复核天数为 0；“新版是否补值”“缺口是否变化”“版本是否稳定”均为 **无法判断**。五个重点日期的历史 D222/selected-source 值另列于 `hla_2013_key_event_recheck.csv`：2013-07-30 为 178.2 mm，07-21 为 45.7 mm，08-09 为 63.0 mm，08-12 为 66.9 mm，08-21 的旧 D222 为空且既有选值为 GHCN 35.1 mm。当前候选没有 HLA 值可比，既有 provenance 状态不变。

### FQA 专项

以下为旧 009 D222 原件重新计算的历史值，不是本次候选的新值：2011: 1614.4 mm / 2012: 1378.2 mm / 2013: 1144.4 mm。旧文件中 2012-09-02 为 240.0 mm、2013-05-26 为 204.0 mm；2013 有 330 个旧 D222 空白日，历史来源审计记录 157 个 unresolved 日。`fqa_2011_2013_recheck.csv` 保留 2013 全年逐日历史值、旧表空白状态和 unresolved 标记。本候选没有 FQA 站，因此无法回答这些极端事件是否仍在新版中；旧 D222 与 `HLLCYCFQ降雨数据.xls` 处于同一观测链，二者一致不构成独立验证。FQA blocker 与先前 `SUSPICIOUS_BUT_UNRESOLVED` 结论保持，不自动解除。

## 版本与实验有效性的边界

- **版本稳定**：目前只能说 SYA 候选中的 1,239 个明确数值与清洗天气表相同；由于后者是派生数据且无旧 SYA raw D222，不能据此判原始版本稳定。
- **版本发生变化但仅记录**：本次没有发现可确认的同站 raw D222 新旧数值变化。清洗表在 D222 空白日仍有数值，属于处理/填补差别，已标明来源类别，不作为原始版本变化。
- **值得未来单独复核**：获取项目内完整的当前五站 D222 快照后，先重做逐日版本审计；若出现变化，再另开影响评估任务。本次不回填天气、不重建基线、不重跑实验。

## 产物

- `results/five_site_d222_version_audit_022/new_d222_snapshot_identity.json`
- `results/five_site_d222_version_audit_022/site_mapping.csv`
- `results/five_site_d222_version_audit_022/existing_source_inventory.csv`
- `results/five_site_d222_version_audit_022/current_d222_yearly_qc.csv`
- `results/five_site_d222_version_audit_022/current_d222_daily_normalized.csv`
- `results/five_site_d222_version_audit_022/d222_version_daily_diff.csv` 与 `d222_version_summary.csv`
- `results/five_site_d222_version_audit_022/hla_111_day_recheck.csv`、`hla_2013_key_event_recheck.csv`、`fqa_2011_2013_recheck.csv`
- `results/five_site_d222_version_audit_022/yca_version_audit.csv`、`sya_version_audit.csv`、`lca_version_audit.csv`、`five_site_version_overview.csv`
- `results/five_site_d222_version_audit_022/final_gate.json`

机器门禁：`results/five_site_d222_version_audit_022/final_gate.json`。下一步仅需将完整的当前五站原始快照放入项目目录，再启动一个独立的只读版本审计；本任务到此停止。
