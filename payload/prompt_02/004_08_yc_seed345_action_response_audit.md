# 004_08：YC seed 3/4/5 action-response 行为审计

## 任务目标

仅基于 `004_05`、`004_07`、`004_07_01`、`004_07_02` 已有正式结果，审计固定 PPO seed 3、4、5 在 YC 站 2014–2023 验证年的动作响应。重点判断 seed 5 是否依据逐年状态/天气调整管理，还是基本执行固定 schedule；解释 seed 5 相对 seed 4 平均少约 49.5 mm 灌溉而产量几乎不降，并判断 seed 5 的 240 kg N/ha 是否为固定高氮模板。

## 硬约束

- 不训练、不重训、不改 PPO、不改 reward、不改约束/动作空间。
- 只做已有结果的后处理。仅当关键逐日字段确实缺失且导致目标无法回答时，才可申请 evaluation-only replay；不得默认 replay。本轮先使用 `004_07_02` 已存在的 30 个 seed×year replay snapshots。
- 不覆盖既有文件或结果目录。只新建本任务约定的 prompt、独立分析脚本、输出目录和中文报告。
- 图表沿用 YC `055_03` / `004_05` 正式结果图语言和可核验脚本，不另创画风。
- 结论区分动作事实、状态/天气关联、因果解释。snapshot 同日天气为事后上下文，不得声称它是 PPO 输入。
- 不 commit、不 push。

## 输入

0. 上游定义和判读口径：`prompt_02/004_07_yc_fixed_ppo_validation_year_pareto_assessment.md`、`prompt_02/004_07_01_yc_all_seed_fixed_model_validation_comparison.md`、`prompt_02/004_07_02_yc_seed5_focus_wp_et_seed3_seed4_reference_replay.md`。沿用固定 checkpoint、年度对齐、seed 3/4/5 参照及 WP_ET/PFP_N 的既有定义；不得重新选 seed 或改变评价目标。
1. `results/yc_random_weather_ppo/004_05/evaluation_step_level_all_models.csv`
2. `results/yc_random_weather_ppo/004_07_02_seed345_etcp_replay/replay_episode_summary.csv`
3. `results/yc_random_weather_ppo/004_07_02_seed345_etcp_replay/snapshots/seed_{3,4,5}/YCA/{2014..2023}/` 下的 `PlantGro.OUT`、`SoilWat.OUT`、`Weather.OUT`、`MgmtEvent.OUT`、`Summary.OUT`。
4. style source：`results/yc_random_weather_ppo/004_05_review_figures/055_03_five_scenario/plot_004_05_seed3_diagnostic.py`；源系列：`src/055_yca_lowIC_site_transfer/run_055_03_yca_lowIC_five_scenario_figures.py`。
5. 读取 `docs/yc_random_weather_004_07_02_seed345_wp_et_replay.md` 及对应正式 CSV 作为数值来源；`004_07`/`004_07_01` 的 prompt 作为此前固定验证与 all-seed 对照的决策上下文。不要用其他训练或新跑数据。

## 分析步骤

1. 检查输入覆盖：三 seed × 十年逐日 trace、replay summary、snapshots、必要字段、episode/action totals 的闭合。保留每个输入的相对路径和 SHA256。
2. 从 action trace 导出每年管理事件：DAP、timestep、action index、灌溉剂量、N剂量和按时间排序的动作序列；与 replay summary 的年度 action signature 和总水氮核对。
3. 用 `timestep` 对应 DSSAT snapshot `DAS` 建立逐日上下文，并保留对齐口径。动作行字段 SWFAC/NSTRES 直接来自 step trace；snapshot 的土壤水、LAI、GSTD/生育阶段、WSPD/NSTD、降雨/辐射/温度同时导出同日和前一 DAS 值。降雨另给前 7 日累计。未捕获 PPO observation vector/JSON 的字段必须显式标缺；同日天气和 snapshot 状态只作为事后对照代理，不冒称精确策略输入。
4. 为每个 seed×DAP 构建跨年状态-动作表，包含 10 年所有可用年份（无动作也保留零剂量），汇总 action propensity、剂量均值/标准差、SWFAC/NSTRES、土壤水、LAI/stage 和 prior-7d rain 的年际差异。报告覆盖率和时间对齐限制。
5. 为每个 seed 的 10 年计算 45 个无序年度对的：完整 action signature 是否完全相同、action DAP 集合 Jaccard、`(DAP,I,N)` tuple Jaccard、归一化 Levenshtein 序列相似度。另报模态 schedule 出现率、独立 schedule 数和 seed 3/4/5 的差异。
6. 用同一批结果逐年比较 yield、irrigation、N、reward、ETCP/WP_ET/PFP_N（存在时）；分析 seed5−seed4 的 yield/water/N 年差、动作日期/次数和水分状态/降雨代理。只给机械层面的解释，不把跨年观察性联系写成因果证明。
7. 形成结论与证据等级。采用以下预先声明规则，并允许在字段不足时判 `INSUFFICIENT`：
   - `seed*_weather_adaptivity=HIGH`：多个年份在重复 DAP 上呈现有意义的剂量/时点/有无动作变化，并与直接记录压力或 snapshot 状态差异方向一致；不能仅由 episode 长短不同解释。
   - `MODERATE`：至少部分重复 DAP 有状态相关的管理变化，但覆盖有限或方向并非处处一致。
   - `LOW`：至少 8/10 年完整 schedule 相同，或动作变化主要由季节结束/终止时间解释，且天气/状态有实际年际差异。
   - `INSUFFICIENT`：action/state 对齐覆盖不足以区分响应和固定 schedule。
   - `seed5_fixed_schedule_evidence=STRONG`：seed5 至少 9/10 年完整 schedule 相同，且至少两类状态/天气代理在相同 DAP 有跨年变化；`MODERATE`：7–8/10；`WEAK`：重复率更低但存在明显重复；`NONE`：没有稳定重复证据。
   - `seed5_high_N_pattern=FIXED`：年度 N 总量和主要施氮 DAP/剂量几乎完全重复、未见与状态差异相匹配的响应；`STATE_RESPONSIVE`：相同 DAP 的 N 施用/剂量随直接状态呈系统变化；`MIXED`：总量或主要时序固定但有部分响应；`INSUFFICIENT`：数据覆盖不足。
8. 生成图表：动作日历、重复施用 DAP 的状态变异对照、seed 3/4/5 年度指标对照、年度 schedule 相似度。复制旧图的画布比例/字体层级/标题、轴、legend、线条、标记、网格和配色。保存 PNG（需要时同时 SVG）。
9. 输出中文 Markdown 报告、CSV 和 JSON，报告列明数据源、缺失、分析定义、结论、因果限制，以及规定的五个 verdict keys。

## 输出路径

- 脚本：`src/run_004_08_yc_seed345_action_response_audit.py`
- 结果目录：`results/yc_random_weather_ppo/004_08_seed345_action_response_audit/`
- 报告：`docs/yc_random_weather_004_08_seed345_action_response_audit.md`

结果目录至少包含：

- `annual_seed345_behavior.csv`
- `action_events_with_context.csv`
- `seed_dap_action_response.csv`
- `action_schedule_similarity_pairs.csv`
- `daily_context_seed345.csv`
- `analysis_summary.json`
- `input_provenance.json`
- `figures/action_calendar_seed345.png`
- `figures/state_variation_at_action_dap.png`
- `figures/annual_metrics_seed345.png`
- `figures/schedule_similarity_seed345.png`

## 报告结论格式

必须原样提供：

```text
seed5_weather_adaptivity = HIGH / MODERATE / LOW / INSUFFICIENT
seed5_fixed_schedule_evidence = STRONG / MODERATE / WEAK / NONE
seed5_water_saving_mechanism = ...
seed5_high_N_pattern = FIXED / STATE_RESPONSIVE / MIXED / INSUFFICIENT
next_step = reward tuning / PPO optimization / observation-action issue / no tuning yet
```

同时给 seed3、seed4 的 weather adaptivity 对照，明确指出 49.5 mm 近似平均差值的逐年来源與动作行为证据。明确列出未完成项。完成后只报告本地状态，不提交、不推送。
