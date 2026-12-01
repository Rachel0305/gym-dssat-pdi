# LCA 最终 WTH 降水来源追踪（028）

## 结论及范围

本审计只读比较 LCA D222、旧清洗天气、早期 QC WTH、基础/lowIC 实验 WTH 和项目记录；**来源链状态为 `PARTIAL`**。最深能追到：053_00 正式实验使用 `DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/LC/CNLC{YY}01.WTH`；其 2000–2023 年 24 个年度文件与基础目录同名 WTH **24/24 个 SHA-256 完全相同**。2000–2013 年的最终 RAIN 与 `CNLC9816.WTH` 多年文件 5,114 个重叠日期 **逐日全同**。这个多年文件是现存的数值对应物，**无法判断它是单年文件的来源还是由单年文件汇编而成**；不能据此证明原始下载来源。

015 历史审计记录了用户提供的背景：“下载来源文件后，将补充天气纳入最终 WTH”；该记录解释为何存在后续替换，但未附逐日下载文件、导入程序或映射 manifest。本次在项目内也没有找到可把每个差异日对应到独立原始文件的证据。因此 447 个改值和 600 个空白转非零的**位置、对照版本和现存对应数值已闭合，最初观测来源与处理规则仍未闭合**。本次未改天气、WTH、D222 或历史结果，未运行 WGEN、DSSAT、PPO。

## 文件链与时间边界

```text
当前 D222 快照（与旧同链表 LCA 非空值一致）
  └─ my_data/HLLCYCFQ降雨数据.xls
       └─ src/weather_preprocess.py → weather_clean/LCA_weather_cleaned.csv
            └─ Leave_One_experiments/wth_generated_qc/LCA/LCA{year}.WTH（数值对照）

历史下载补充天气（015 有文字记录；原下载件/逐日导入清单未定位）
  └─ 2000–2013 最终年度 WTH：DSSAT_auto_validation/..._013/LC/CNLC{YY}01.WTH
       ↔ CNLC9816.WTH（现存多年对应物，复制方向未知）
       = ..._013_lowIC_manual/LC/CNLC{YY}01.WTH（24 年逐文件同哈希）
            └─ 053_00 completed_formal 实验的 lowIC 输入根目录
```

链的逐步路径、文件角色、文件系统修改时间、Git 可追踪情况及证据等级见 [`lca_weather_chain.csv`](../results/lca_wth_provenance_028/lca_weather_chain.csv)。当前 D222 原件为 `data/external/人工大气观测降雨蒸发能见度日值.xls`；本次轻量逐日读取的是[022 重审标准化快照](../results/five_site_d222_version_audit_022_rerun_20261007/current_d222_daily_normalized.csv)。022 的 LCA 年度表确认旧 `my_data/HLLCYCFQ降雨数据.xls` 与当前原件共同日期的非空数值无变化。`src/weather_preprocess.py` 选择 `20-20合计(mm)`、保持日期、把雨量空白转成 0，生成旧 cleaned CSV；它没有 WTH 写入步骤。[026 转换追踪](weather_conversion_trace_026.md)也记录了这一缺口。

`Leave_One_experiments/wth_generated_qc/LCA/LCA{year}.WTH` 是较早清洗链的**数值对照**：下述 447 个日期其 RAIN 等于 D222，600 个日期其 RAIN 为 0。[年度 QC 汇总](../Leave_One_experiments/wth_generated_qc/wth_generation_summary_qc.csv)列 24 年结构状态 `ok`。这批文件的文件系统时间晚于基础目录最终 WTH，故不能从文件名或时间推断它们是最终 WTH 的先行生成阶段。`CNLC9816.WTH` 的文件系统时间也晚于部分年度 WTH；时间戳只记录本机文件状态，不能当作下载或加工顺序。当前 Git 历史能定位 cleaned CSV 的整理提交 `107b14b`、`d5df019`（2026-06-04），未为这些 WTH 提供可核的生成提交或原始导入命令。

24 年年度 WTH 的逐文件时间与哈希另见 [`lca_wth_file_inventory.csv`](../results/lca_wth_provenance_028/lca_wth_file_inventory.csv)。

## 逐日差异

以 D222 原始日期标签对齐 2000–2023 年 8,766 个最终 WTH 日值；两个实验输入目录的 RAIN 无差别。与 026 一致，原表非空的 1,052 个日期中 **447 个**与最终 WTH 不同，另 **600 个**原表空白日期在最终 WTH 为正雨量。全部 1,047 个 RAIN 差异都在 2000–2013 年，且都与 `CNLC9816.WTH` 同日数值相同；2014–2023 年未见这两类差异。两类逐日记录、D222 原行号、旧 cleaned 值、QC WTH 值、最终/多年 WTH 值及最终文件行号分别保存于 [`lca_changed_nonmissing_days.csv`](../results/lca_wth_provenance_028/lca_changed_nonmissing_days.csv)和[`lca_blank_to_rain_days.csv`](../results/lca_wth_provenance_028/lca_blank_to_rain_days.csv)。计算摘要见 [`difference_summary.json`](../results/lca_wth_provenance_028/difference_summary.json)。

| 类别 | 数量与年份 | 数值范围/解释 |
|---|---|---|
| D222 非空值改变 | 447 天，2005–2013 年；各年 42–56 天 | `RAIN_wth−RAIN_d222` 最小 −83.6、最大 +10.7 mm；平均 −1.802 mm，平均绝对差 2.465 mm，最大绝对差 83.6 mm。替代值与现存多年 WTH 一致，但独立下载原件和算法未定位。 |
| D222 空白变为正雨量 | 600 天，2000–2013 年；其中 2000–2004 年 400 天、2005–2013 年 200 天 | cleaned 与早期 QC WTH 均为 0；最终年度与多年 WTH 均为正值。不能据此称这些值是 D222 本身的补测，也不能把 600 天一概称为“缺测插值”。 |

015 审计报告的 **647 个训练期 RAIN 差异**与本次 **1,047 个全期差异**口径不同：训练期 2005–2013 年包含 447 个非空改值和 200 个空白转正值；本次另覆盖 2000–2004 年 400 个空白转正值。015 的“1,113 处”是训练期 RAIN、SRAD、TMAX、TMIN **四变量**且设有舍入容差的单元格数，不能拿来当全期降水差异数。[015 来源审计](sy_lc_random_weather_source_audit_015.md)明确记录了 647 个训练期 RAIN 差异和历史下载补充背景。

## 七个问题的回答

1. **当前实验 WTH 来自哪里？** 以冻结 053_00 lowIC 实验为可核对象，[配置与运行 manifest](../benchmark_results/053_00_lca_lowIC_expanded_action_maskableppo/053_00_run_manifest.json)解析到 `..._013_lowIC_manual/LC`。其中年度 WTH 与基础目录同名文件完全相同。其他 LCA 实验可能选用不同根目录或 061 天气增强变体，不能把 053_00 的来源概括为所有实验。
2. **是否仍基于 D222？** 是，旧 cleaned 和早期 QC WTH 保留 D222 `20-20合计(mm)` 同日期数值；最终 2014–2023 RAIN 与其一致，2000–2013 是 D222 链与后续补充值混合，不能称最终每个日值都直接来自 D222。
3. **447 个改值来自哪里？** 可定位到最终年度 WTH 与 `CNLC9816.WTH` 的相同数值，且与 D222/旧 QC WTH 不同；015 记有下载补充天气的历史说明。**具体下载数据集、站号、逐日选值规则和导入命令未定位**，不能进一步归因。
4. **600 个空白转非零来自哪里？** 同样与多年 WTH 数值一致，旧 cleaned/QC 为 0；最终首次可见的独立来源文件未定位。015 根据过往用户确认将 D222 雨量空白作为无雨 0 mm，这是项目旧处理口径；026/027 指出尚缺 CERN 官方空白字典。无论采用哪一口径，最终 600 个正值都不是原 D222 空白单元格直接给出的数值。
5. **有实验记录支持吗？** 053_00 manifest 支持“最终 lowIC WTH 被正式实验使用”；015 报告支持“曾下载补充天气”的历史背景；两者均不构成逐日原下载文件的校验链。Git 中未定位到对应 WTH 的生成提交。
6. **是否需要重新处理 LCA？** 本审计**没有证据要求立即改天气或重跑历史实验**。先获取下载原件、哈希、站点/日期/变量映射及导入程序，核实 2000–2013 替换合理性；若有重大不一致，再按实际使用版本做隔离影响评估。历史结果保留并标注天气版本与来源限制。WGEN 拟合来源的 015 非降水缺口仍按其门禁独立处理。
7. **影响论文方法吗？** 是。对 053_00 等使用该 lowIC WTH 的分析，写成“降水基于 CERN D222 20–20 人工观测，并在 2000–2013 年天气文件中含历史补充替代值；最终 WTH 版本用于模拟”。不要写“五站全部 RAIN 均是未经修订的 D222 原值”，也不要将补充值称为已核实的某独立气象站观测。若论文只分析 2014–2023 验证年，可更具体说该窗口逐日 RAIN 与 D222 同日期数值一致，同时保留 D222 日期锚定限制。

门禁见 [`final_gate.json`](../results/lca_wth_provenance_028/final_gate.json)。本任务到来源追踪为止；没有修复数据、生成天气、运行模型或训练。
