# 010 HLA 随机天气增强 + 8-seed MaskablePPO 恢复任务

## 0. 原始补充数据放置位置

请将刚下载的 **海伦站 2000–2008 年农田气象监测原始文件**原样放入：

`data/external/nesdc_hla_2000_2008/raw/`

要求：

1. 保留下载时的原始文件名与原始格式；
2. 不手工排序、不改字段名、不填空白、不另存覆盖；
3. 若下载包包含 README、数据说明、字段说明、元数据或多个原始文件，全部一起原样放入该目录；
4. 开始任务后先对目录内所有原始文件记录相对路径、文件大小、mtime、SHA-256；
5. 这些文件视为只读 provenance evidence，不得修改。

---

# 1. 任务背景

前序任务：

- `008_hl_fq_wgen_random_weather_8seed.md`
- `009_cern_d222_rain_provenance_reaudit.md`

已经确认：

- HLA WGEN 拟合期冻结为 `2004-01-01` 至 `2013-12-31`；
- HLA 最终验证期冻结为 `2014-01-01` 至 `2023-12-31` 实测历史天气；
- HLA 使用 `lowIC`；
- 008 中 HLA 的 TMAX / TMIN / SRAD 候选补值已经通过筛选；
- HLA 当前 RAIN gate 的核心 blocker 是：`2004-01-01` 至 `2004-08-31` 在 CERN D222 中连续 244 天三个降水字段全空白；
- 009 判定：`HLA_2004_RAIN = INCOMPLETE_RECORD`，`READY_TO_RESUME_008 = FALSE`；
- 现在新增了国家生态科学数据中心 / 海伦站 **2000–2008 年农田气象监测数据**，目标是仅先解决 HLA 分支；
- FQA 分支继续保持 `BLOCKED_BY_FQA_RAIN_INCONSISTENCY`，本任务禁止处理 FQ。

本任务目标是：

> **先闭合 HLA 2004 降水 provenance；若且仅若 HLA source/fitting-weather gate PASS，再继续完整 HLA WGEN 随机天气增强，并运行 8 个 PPO seeds × 100K steps，最后在 2014–2023 实测天气上验证，并与 HLA historical-weather 8-seed baseline 对比。**

---

# 2. 训练规模冻结

本任务训练规模固定为：

- PPO seeds：`0,1,2,3,4,5,6,7`
- 每个 PPO seed：**请求 `100,000` training steps**
- 若 SB3 rollout 边界导致实际步数略高于 100,000，允许自然 overshoot，但不得为了凑整人为截断；必须逐 seed 记录：requested_timesteps、actual_timesteps、final checkpoint step
- 算法：保持现有正式 HLA `MaskablePPO`
- 不修改 PPO 超参数，除非原冻结 HLA 配置本身要求站点级参数
- 不使用 FQ/YC PPO checkpoint 初始化 HLA
- 每个 PPO seed 独立初始化，但共享同一冻结 HLA random-weather weather-seed pool

---

# 3. Weather seed contract 冻结

沿用已经核实的 YC WGEN-PPO contract。

## 3.1 Weather seeds

训练 weather seeds：`1001–1080`（80 个）

held-out weather seeds：`1081–1100`（20 个）

要求：

1. PPO seed 与 weather seed 完全分离；
2. PPO seeds 0–7 必须使用同一套固定 80-member training weather pool；
3. 不因 PPO seed 不同重新生成不同 weather pool；
4. held-out 20 个 weather seeds 禁止进入 PPO training；
5. weather seeds 1001–1100 固定，不重抽、不替换失败天气 realization；
6. 如某个 realization QA FAIL，保留失败证据，不偷偷换 seed。

## 3.2 Runtime weather mechanism

必须沿用 YC 已核实的正确 WGEN runtime 路线：

1. task-local FileX 副本中设置 `METHODS.WTHER=W`；
2. 每个 episode 前按冻结 schedule 将 weather seed 注入 PDI `rseed1_`；
3. 不得仅设置 `random_weather=true` 而保留 `WTHER=M`；
4. runtime weather QA 必须基于 DSSAT 实际读取/产生的逐日 `RAIN/SRAD/TMAX/TMIN`；
5. 必须计算 daily-sequence hash；
6. 不得用输入 `.WTH` 文件 hash 代替 runtime weather sequence 证据。

---

# 4. 冻结实验设置

以下内容不得修改：

1. 站点：`HLA`
2. IC：`lowIC`
3. historical fitting period：`2004–2013`
4. final validation：`2014–2023` 实测历史天气
5. reward
6. 16-action joint action space
7. irrigation levels：`0 / 15 / 30 / 45 mm`
8. nitrogen levels：`0 / 40 / 80 / 120 kg/ha`
9. action mask 与 safety constraints
10. 现有 7-day irrigation/fertilization interval semantics
11. DAP irrigation caps
12. seasonal irrigation / N caps
13. cultivar / soil / management baseline
14. 100K checkpoint evaluation convention
15. historical-weather baseline 原结果

注意：

- HL seed5 的旧“6 天施氮”异常已经通过 2014 runtime trace 定因为 evaluator DAP 与 wrapper safety DAP 的启动期口径差异，不得再把它当成 mask bypass；
- action interval audit 如需复核，应以 wrapper decision-time DAP / safety state 为准，不得直接用 evaluator daily CSV DAP 做唯一判据。

---

# 5. Phase A：HLA 2004 降水 provenance 恢复

## 5.1 新数据原始审计

读取：

`data/external/nesdc_hla_2000_2008/raw/`

自动识别其中的海伦站气象数据文件和字段说明。

必须报告：

1. 文件列表和 SHA-256；
2. 实际时间范围；
3. 站点名称 / 站点代码；
4. 日尺度还是其他时间尺度；
5. precipitation 字段原始名称；
6. precipitation 单位；
7. 缺测编码；
8. 0 mm 与 blank / NA 的语义；
9. 日期字段定义；
10. 是否存在质量控制码；
11. 2004 年是否 366 天完整；
12. 2004-01-01 至 2004-08-31 是否有逐日 precipitation evidence。

不得因为文件标题写“2000–2008”就默认 2004 完整。

## 5.2 与 D222 / 项目旧雨量 overlap 核对

至少同时比较：

- 新下载 NESDC HLA 2000–2008 数据；
- CERN D222 HLA；
- 项目旧 `HLLCYCFQ降雨数据.xls`；
- 008 已缓存的 NASA / GHCN precipitation candidates；
- 现有 HLA `.WTH` 仅作为历史实现参考，不作为独立 provenance 证据。

重点：

### A. 2004-09-01 至 2004-12-31

这是 D222 有真实降雨值的重叠段。

比较 same-day、shift -1、shift 0、shift +1，并报告 overlap days、wet/dry agreement、MAE、RMSE、cumulative difference、exact match rate，确认日界和单位。

### B. 2004-01-01 至 2004-08-31

检查新 NESDC 数据是否可以直接解释/替代 D222 的连续 244 天全空白段。

不得先验规定必须用新数据覆盖整年 2004。

最终 source policy 由证据决定，但每一天最终必须有：

`date, rain_mm, source, source_file, source_reason, qc_status`

## 5.3 HLA RAIN gate

只有以下条件全部满足才能 PASS：

1. 2004–2013 每日日期完整；
2. 每日 RAIN 都有可信 provenance；
3. 2004 1–8 月不再依赖“D222 blank = 0”这种未证实解释；
4. 新 NESDC 数据与 D222 / 原表不存在不可解释的单位或日期冲突；
5. RAIN 非负；
6. 极端值有基本物理检查；
7. 2004 年累计量与事件序列不再呈现明显“前 8 个月停测”特征。

输出：`HLA_RAIN_PROVENANCE = PASS / FAIL`

若 FAIL：`READY_FOR_HLA_WGEN = FALSE`，并立即停止，不生成 CLI、不运行 WGEN、不训练 PPO。

---

# 6. Phase B：构建 HLA 2004–2013 fitting weather

仅当 Phase A PASS 后执行。

沿用 008 已审计通过的 TMAX/TMIN/SRAD 候选补值与偏差订正逻辑，不重新下载 NASA POWER，不重新调门槛。

构建完整：`DATE, RAIN, SRAD, TMAX, TMIN`

必须执行：

1. expected days = 3653；
2. no duplicate date；
3. no missing date；
4. no NA；
5. `TMAX >= TMIN`；
6. `RAIN >= 0`；
7. `SRAD >= 0`；
8. 记录每个填补/替换字段的 provenance；
9. 年尺度和月尺度 summary；
10. precipitation wet-day count / annual total / maximum daily rain；
11. SRAD / TMAX / TMIN physical range；
12. 所有 source files 与中间产物 SHA-256。

输出：`HLA_FITTING_WEATHER_QC = PASS / FAIL`

只有 PASS 才进入 Phase C。

---

# 7. Phase C：生成 HLA `.CLI`

仅当 fitting weather PASS 后执行。

要求：

1. 使用 HLA 2004–2013 最终 fitting weather；
2. 按 DSSAT/WGEN 既有正式方法拟合月统计参数；
3. 生成 HLA 专属 `.CLI`；
4. 不复用 YC 的 `CNYC.CLI` 参数；
5. 保存参数计算过程、月统计表、CLI 文件 hash；
6. 复核 station coordinates / elevation / header；
7. 保存可重复生成脚本和配置；
8. 不得根据 2014–2023 validation weather 调 CLI 参数。

---

# 8. Phase D：WGEN 100-member weather contract

生成/定义：

- training weather seeds：1001–1080
- held-out weather seeds：1081–1100

要求：

1. 100/100 weather seeds 均有明确产物/运行记录；
2. 固定 seed，不替换失败项；
3. 验证 seed reproducibility；
4. 相同 weather seed 重放必须产生相同 daily weather sequence hash；
5. 不同 weather seed 不应全部产生相同 daily sequence；
6. 保存每个 seed 的 weather metadata；
7. 训练池与 held-out pool 无交集。

---

# 9. Phase E：Weather climate QA

不要照搬 YC 旧 106-day crop-season QA 作为完整门禁。

本次 HLA 至少完成：

## 9.1 全年统计

比较历史 fitting weather 与 WGEN realizations：annual precipitation、wet-day count、maximum 1-day rain、dry-spell statistics、annual/monthly SRAD、annual/monthly TMAX、annual/monthly TMIN。

## 9.2 crop-season 统计

按 HLA 正式 crop season / episode weather usage window 比较：crop-season precipitation、wet-day count、maximum rain、dry-spell distribution、SRAD tails、TMAX/TMIN distribution。

## 9.3 held-out QA

held-out 1081–1100 只做天气 QA，不参与 PPO training。

输出：`HLA_CLIMATE_COVERAGE = PASS / PARTIAL / FAIL`

若存在尾部覆盖不足，可以标 `PARTIAL`，但必须明确变量、尾部和是否允许继续 PPO。若冻结门槛 FAIL，则停止 PPO。

---

# 10. Phase F：DSSAT runtime smoke

只有 weather QA 达到允许继续的状态后执行。

至少检查：

1. task-local FileX：`WTHER=W`
2. `rseed1_` weather seed injection 生效；
3. runtime daily RAIN/SRAD/TMAX/TMIN 与预期 weather seed 一致；
4. daily hash 可重复；
5. 不同 seeds 能产生不同天气；
6. HLA IC / cultivar / soil / reward / mask 未改变；
7. 不出现 NaN / crash / weather fallback；
8. 不偷偷回退到 measured `WTHER=M`。

输出：`HLA_WGEN_RUNTIME_SMOKE = PASS / FAIL`

FAIL 即停止训练。

---

# 11. Phase G：HLA random-weather PPO 8 seeds

只有所有前置 gate 允许继续后运行。

PPO seeds：`0,1,2,3,4,5,6,7`

每 seed：**requested = 100,000 training steps**

要求：

1. 每 seed 独立模型目录；
2. 同一个固定 80-weather-seed training pool；
3. episode weather schedule 对 8 个 PPO seeds 保持可比；
4. 保存 PPO seed、episode index、assigned weather seed、runtime daily weather hash、timesteps、checkpoint；
5. 不用 held-out 1081–1100 训练；
6. 不 cherry-pick seed；
7. 某个 seed 如果 smoke / runtime gate FAIL，保留失败证据，不绕 gate；
8. 训练完成后记录每 seed：requested steps、actual steps、final checkpoint、runtime、weather episodes count、unique weather seeds used、failures/retries。

---

# 12. Phase H：2014–2023 observed-weather validation

对成功完成 100K 的每个 HLA PPO seed，使用 HLA `2014–2023` **实测历史天气**做正式 validation。

禁止：

- 用 WGEN held-out weather 替代最终 observed validation；
- 用 2014–2023 数据重新拟合 CLI；
- 根据 validation 结果回头调天气生成参数。

至少输出每 seed × year：yield、irrigation total、nitrogen total、irrigation events、N events、PFP_N（若现有定义可得）、episode return、annual management sequence、action calendar、weather year。

若 exact NUE / ET WUE 所需字段在当前正式 runner 中不存在，继续标记 unavailable，不自行推导替代指标。

---

# 13. 与 historical-weather 8-seed baseline 对比

读取既有 HLA historical-weather baseline（seeds 0–7，100K，validation 2014–2023），不要重跑。

## 13.1 性能

比较 random-weather vs historical-weather：yield、irrigation、N、PFP_N、reward/return。

报告 per-seed、seed mean、median、SD、range、per-year distribution。

## 13.2 年际策略响应

沿用既有 annual-policy 分类逻辑：

- A = `YEAR_SPECIFIC_POLICY`
- B = `MOSTLY_STABLE_WITH_VARIATION`
- C = `IDENTICAL_ACROSS_YEARS`

分别统计 historical-weather 和 random-weather 的 A/B/C counts、exact sequence frequency、management timing diversity、irrigation/N dose diversity。

## 13.3 Seed sensitivity

不要预设随机天气会改善稳定性。

比较 seed-to-seed output similarity、yield/water/N dispersion、policy sequence diversity、site-level seed sensitivity。

只允许根据结果判断：`IMPROVED / NO_CLEAR_CHANGE / WORSE / MIXED`。

不得为了符合研究假设筛 seed。

---

# 14. 输出目录

本任务所有新结果放入版本化目录，例如：

`results/hla_random_weather_8seed/010/`

建议结构：

- `source_audit/`
- `fitting_weather/`
- `cli/`
- `wgen_qc/`
- `runtime_smoke/`
- `training/`
- `validation/`
- `analysis/`
- `plots/`
- `metadata/`

不得覆盖 008 / 009 / historical baseline 原始产物。

---

# 15. 文档与图

至少生成：

`docs/hla_random_weather_8seed_010_report.md`

内容包括：数据 provenance、HLA 2004 补源结果、fitting weather QC、CLI、80+20 weather seed contract、climate QA、runtime smoke、8-seed training status、2014–2023 validation、historical vs random comparison、seed sensitivity、limitations、final diagnosis。

同时生成一份简洁任务记录 PPT：

`docs/hla_random_weather_8seed_010_record.pptx`

PPT 只需用于实验留档，简洁展示：数据链、weather-seed contract、gate、8-seed completion、random vs historical 核心图、最终结论。

若环境中无法安全生成 PPT，不得因此阻断科学计算；在报告中说明并保留 md 主记录。

每个成功 PPO seed 按既有 HLA/YC 风格至少生成：annual metrics、annual management、reward/return、annual trends、action calendar、management doses，并生成 site-level summary plots。

---

# 16. Git / provenance

1. 不修改与本任务无关的已有工作区改动；
2. 原始外部数据默认不 commit，除非项目现有规则明确允许；
3. 可 commit：prompt、audit scripts、configs、machine-readable metadata、md report、small summary CSV/JSON；
4. 大型模型 checkpoint / weather realizations 按项目现有 Git/LFS 规则处理；
5. 不混入其他研究任务改动；
6. 完成后给出拟提交文件列表与建议 commit message；
7. **未获得用户明确确认前不要 push 到 GitHub**。

建议 commit message：

`hla: add WGEN random-weather 8-seed experiment`

---

# 17. Machine-readable final status

最终必须输出 machine-readable summary，例如：

```json
{
  "site": "HLA",
  "rain_provenance_gate": "PASS|FAIL",
  "fitting_weather_qc": "PASS|FAIL|NOT_RUN",
  "cli_generated": true,
  "climate_coverage": "PASS|PARTIAL|FAIL|NOT_RUN",
  "runtime_smoke": "PASS|FAIL|NOT_RUN",
  "training_weather_seeds": "1001-1080",
  "heldout_weather_seeds": "1081-1100",
  "ppo_seeds_requested": 8,
  "ppo_seeds_completed": 0,
  "requested_timesteps_per_seed": 100000,
  "historical_validation_years": "2014-2023",
  "historical_vs_random_comparison": "COMPLETE|PARTIAL|NOT_RUN",
  "final_status": "..."
}
```

---

# 18. 停止规则

必须逐 gate 停止，不允许“先跑了再说”。

顺序：

`HLA 2004 RAIN provenance`
→ `fitting weather QC`
→ `.CLI`
→ `WGEN / climate QA`
→ `DSSAT runtime smoke`
→ `8-seed PPO`
→ `2014–2023 observed validation`
→ `historical vs random comparison`

任一关键 gate FAIL：

1. 停止所有后续阶段；
2. 保存证据；
3. 不修改门槛；
4. 不重抽 weather seed；
5. 不 cherry-pick PPO seed；
6. 明确报告最小恢复条件。

FQA 在本任务中始终保持冻结和阻断状态，不读取、不修复、不训练。
