# Codex Prompt：HL / FQ 按 YC 冻结流程构建 WGEN 随机天气并开展 8-seed PPO 训练

## 任务定位

本任务是历史天气 baseline（HL 8/8；FQ 7/8 + seed7 smoke blocked）之后的**独立随机天气增强实验**。

目标：对 HL（HLA）和 FQ（FQA）分别复制 YC 已验证的 WGEN 随机天气增强逻辑，在**不改变 reward、action space、action mask、IC、PPO 算法与固定 100K checkpoint 规则**的前提下，仅改变训练天气 regime，然后分别运行 8 个 PPO seeds，并继续使用 2014–2023 实测历史 `.WTH` 做最终验证。

本任务不是新的天气生成方法研究；优先复用 YC 已经冻结并实际成功用于 PPO 的代码、配置、质量控制与 weather-seed contract。不要使用已经失败的 moving-block bootstrap `004_24A / 004_24B` 路线。

---

# 一、首先回答：是否需要重新下载 HL / FQ 气象数据？

**不要默认重新下载。先做只读数据源与质量审计。**

1. HL 当前 historical baseline 的训练天气年份为 **2004–2013**；验证年份为 **2014–2023**。
2. FQ 当前 historical baseline 的训练天气年份为 **2005–2013**；验证年份为 **2014–2023**。
3. 先检查项目中已有的 HL / FQ：
   - 原始站点气象数据；
   - 已整理日值数据；
   - `.WTH` 文件；
   - 早期天气清洗记录；
   - 数据来源、缺失值、插补方式、单位、坐标与站点信息。
4. **现有 `.WTH` 只能作为 WGEN 拟合候选，不能因为“DSSAT 能跑”就直接默认适合拟合 WGEN。**
5. 只有在以下情况之一出现时，才允许重新下载/补充外部气象数据：
   - `RAIN / SRAD / TMAX / TMIN` 有缺口；
   - 数据来源或处理 provenance 无法确认；
   - 存在明显异常或物理 QC 失败；
   - 现有 `.WTH` 是旧版粗糙填补、占位数据或已知不完整来源；
   - 与独立/官方来源交叉检查后发现明显不可信。
6. 如果现有训练期天气经过审计后已经连续、完整、来源可靠且适合 WGEN fitting，则**直接复用，不重复下载**。
7. FQ 不要仅为了“凑够 10 年”而擅自加入 2004 年。当前 frozen training split 是 **2005–2013**，除非现有正式设计本身要求修改，否则保持不变。

先输出：

`WEATHER_SOURCE_AUDIT = REUSE_EXISTING / RECONSTRUCT_REQUIRED / BLOCKED`

并分别说明 HL、FQ 的判断依据。

---

# 二、冻结 YC 的参考流程，不要凭记忆重新设计

开始 HL/FQ 工作前，先追溯并记录 YC 实际成功路线的 provenance，包括：

- YC 2004–2013 fitting weather 的最终文件；
- YC 最终 `.CLI` 生成脚本/工具与参数定义；
- DSSAT/WGEN 调用方式；
- `weather_seed` 如何传入；
- 训练 weather pool 与 held-out pool 如何组织；
- runtime smoke / WTH 字节或逐日天气一致性检查；
- climate coverage audit；
- PPO 如何从 random-weather pool 取天气；
- YC 最终 100K checkpoint 与 2014–2023 observed-weather replay 的调用链。

**必须复用实际代码与 provenance，不要重新手写一套“看起来像 WGEN”的近似实现。**

YC 当前应沿用的 weather-seed contract：

- `weather_seed = 1001–1080`：80 套训练随机天气；
- `weather_seed = 1081–1100`：20 套 held-out WGEN 天气；
- PPO seed 与 `weather_seed` 是不同随机体系；
- 所有 PPO seeds 使用同一套固定 weather pool，不为每个 PPO seed 重新生成不同天气池。

如代码中的正式冻结 contract 与上述记录存在差异，以实际已成功的 YC provenance 为准，并在报告中解释。

---

# 三、构建 HL / FQ 的 WGEN fitting weather

## 3.1 HL

目标训练拟合期：**2004-01-01 至 2013-12-31**。

至少包含：

- `DATE`
- `RAIN`
- `SRAD`
- `TMAX`
- `TMIN`

## 3.2 FQ

目标训练拟合期：**2005-01-01 至 2013-12-31**。

同样至少包含：

- `DATE`
- `RAIN`
- `SRAD`
- `TMAX`
- `TMIN`

## 3.3 数据源优先级

按以下顺序处理：

1. 项目中已有的原始/官方站点日数据；
2. 项目中已有、provenance 可追溯且 QC 合格的逐日数据；
3. 已有 `.WTH`，但必须先确认不是占位、错误填补或已知不完整数据；
4. 只有缺口或可信度不足时才使用外部数据补源。

### 外部补源原则参考 YC，而不是机械照搬站点名称

YC 的经验是：

- `TMAX / TMIN / SRAD`：外部日值必须先用训练期重叠观测做 bias correction，再**只填缺失日期**，不得覆盖有效站点值；
- `RAIN`：不能因为 NASA POWER 可获取就自动使用；必须先验证湿日/干日一致率和降雨统计；YC 采用的门槛为 **wet/dry agreement ≥ 80%**，未通过则拒绝该降雨源；
- 若外部降雨源失败，应优先寻找可靠的邻近站点或官方降雨数据，并记录站点距离、重叠期一致性和采用原因。

不要假设 HL/FQ 一定有与 YC 相同的 ChinaFLUX 或 GHCN 站点；先找对应站点真实可用的数据源。

---

# 四、WGEN fitting weather 的强制 QC

每个站点的 fitting weather 在生成 `.CLI` 前必须通过：

1. 日期连续；
2. 无重复日期；
3. `RAIN / SRAD / TMAX / TMIN` 无缺失；
4. `TMAX >= TMIN`；
5. `RAIN >= 0`；
6. `SRAD >= 0`；
7. 单位与 DSSAT/WGEN 要求一致；
8. 无 2014–2023 数据泄漏进入 fitting / bias correction；
9. 对每个变量记录：
   - 原始观测天数；
   - 外部补缺天数；
   - 补缺来源；
   - bias correction 参数；
   - 重叠期 MAE / RMSE / correlation（能算则算）；
   - 物理 QC 失败数。

输出 machine-readable audit。

如果任一关键变量无法构建可信的连续 fitting weather：

`STOP_BEFORE_WGEN = TRUE`

不要为了进入 PPO 而填造数据。

---

# 五、生成站点 `.CLI` 与 100 套 WGEN 天气

分别生成 HL、FQ 的站点 `.CLI` 文件。

要求：

1. 完全复用 YC 已验证的 DSSAT/WGEN 参数定义和 `.CLI` 生成路径；
2. 站点气候统计参数只能来自各自的 training fitting period；
3. 不使用 2014–2023 observed validation weather 调参；
4. 保存 `.CLI` 文件、参数表、输入 fitting-weather hash、生成脚本 hash 和 provenance。

随后使用：

- `weather_seed = 1001–1080` → training pool（80）
- `weather_seed = 1081–1100` → held-out pool（20）

生成/实例化 100 套随机天气 realization。

必须确认：

- 同一 `weather_seed` 可复现；
- 不同 `weather_seed` 生成不同天气；
- HL 与 FQ 分别使用自己的 `.CLI`；
- PPO seed 0–7 不改变天气池成员本身；
- 每次 episode 实际使用了哪一个 `weather_seed` 必须可追踪。

---

# 六、随机天气质量控制与 coverage gate

**在 PPO 训练前完成。QA 未通过不得启动 PPO。**

对 training 80 套与 held-out 20 套至少检查：

- 季节/全年累计降雨；
- 月降雨；
- 湿日数；
- 最长连续无雨天数；
- `TMAX / TMIN` 均值及极端值；
- `SRAD` 均值及低/高尾部；
- 关键分位数（建议 P5 / P50 / P95）；
- 物理不可能值；
- seam / 日期连续性 / DSSAT 可读性；
- runtime 读取的逐日天气是否与目标 realization 一致。

### 比较口径

A. fitting-period observed weather：用于说明生成器是否保持训练期气候统计；

B. held-out WGEN 20 套：用于检查生成分布是否稳定；

C. 2014–2023 observed `.WTH`：只在内部 QA 和 runtime gate 通过后做**描述性 coverage audit**，不得据此反复调 WGEN 参数直至覆盖验证期。

给出：

`CLIMATE_COVERAGE = PASS / PARTIAL / FAIL`

并明确尾部缺口。

不要因为极端验证年超出训练支持范围就悄悄重调参数；若只能达到 `PARTIAL`，如 YC 一样保留局限并继续与否按既有 YC gate 规则判断。

---

# 七、DSSAT runtime smoke

在正式 PPO 训练前，对 HL、FQ 各至少选取：

- 1 套 training random weather；
- 1 套 held-out random weather；

完成 DSSAT runtime smoke。

确认：

- DSSAT 实际读取 random weather，而非回退历史 `.WTH`；
- 逐日 `RAIN / SRAD / TMAX / TMIN` 与指定 realization 一致；
- 站点、土壤、品种、IC 未被意外改变；
- action space / reward / mask 与 historical baseline 相同；
- 无 WGEN seed 与 PPO seed 混淆。

若 runtime smoke 失败：停止，不启动 PPO。

---

# 八、PPO 训练：HL / FQ 各 8 seeds

只有天气 QC 与 runtime smoke 达到允许训练的状态后才开始。

PPO seeds：

`0, 1, 2, 3, 4, 5, 6, 7`

### 冻结条件

- 算法：现有 `MaskablePPO`；
- action space：16 joint actions；
- reward：与 historical baseline 完全一致；
- action mask / irrigation-N safety contract：完全一致；
- HL：保持 `lowIC`；
- FQ：保持 `originIC`；
- total training steps：**100,000 environment steps / seed**；
- checkpoint：固定使用 100K，不事后挑最好 checkpoint；
- training weather：各站固定的 80-member WGEN training pool；
- weather sampling contract 对所有 PPO seeds 一致；
- 不因某 seed 结果差而改 reward、mask、天气池或超参数。

每个 PPO seed 保存：

- config snapshot；
- checkpoint + hash；
- training log；
- 每 episode 使用的 `weather_seed`；
- weather realization provenance；
- smoke / preflight 结果。

如果某个 seed 被已有 smoke gate / preflight 阻断，不绕过；保存失败证据并计入 seed coverage。

---

# 九、最终验证：2014–2023 实测天气

随机天气只用于训练。

所有完成的 HL / FQ PPO seeds 均在各自 **2014–2023 observed historical `.WTH`** 上逐年验证。

不得将 2014–2023 observed weather 加入训练 weather pool。

每个 seed × year 至少输出：

- grain yield；
- total irrigation；
- total N；
- irrigation events；
- N events；
- PFP_N；
- NUE（仅在有精确作物吸氮量时）；
- WUE / WP_ET（仅在有精确 ETCP / Summary.OUT 时）；
- reward / return；
- 完整逐日 action；
- 标准化 management-event sequence。

---

# 十、与 historical-weather baseline 做严格对照

HL random-weather 8-seed 对照：

- HL historical：2004–2013 WTH training baseline；
- HL random：HL WGEN 80-weather training pool；
- validation 都是 2014–2023 observed WTH。

FQ random-weather 8-seed 对照：

- FQ historical：2005–2013 WTH training baseline；
- FQ random：FQ WGEN 80-weather training pool；
- validation 都是 2014–2023 observed WTH。

比较：

1. 各 seed 的十年平均 yield / irrigation / N / PFP_N；
2. 可用时比较 NUE / WUE；
3. 逐年表现；
4. seed 间离散程度；
5. 年际管理策略分类：
   - `YEAR_SPECIFIC_POLICY`
   - `MOSTLY_STABLE_WITH_VARIATION`
   - `IDENTICAL_ACROSS_YEARS`
6. historical → random weather 后：
   - 是否减少极端失败年；
   - 是否改变资源投入；
   - 是否提高年际策略适应性；
   - 是否降低或增加 seed sensitivity。

不要只挑一个最好 seed 作比较。必须报告所有成功 seed 以及失败/blocked seed。

---

# 十一、绘图

复用 YC 和 005 的绘图体系。

对每个完成的 HL/FQ random-weather PPO seed 输出与 historical baseline 同口径图：

- annual metrics；
- annual management；
- reward；
- annual trends；
- action calendar；
- management action doses by year。

另外生成：

- HL historical vs random seed-distribution comparison；
- FQ historical vs random seed-distribution comparison；
- A/B/C 策略分类对比；
- historical vs random 的 seed-matched 指标差异图；
- climate coverage 图。

不得手工修改图中数据。

---

# 十二、报告与任务记录

所有说明、分析记录和实验设计放入 `docs/`。

至少生成：

1. `docs/hl_fq_wgen_weather_source_audit.md`
2. `docs/hl_fq_wgen_weather_generation_qc.md`
3. `docs/hl_fq_random_weather_8seed_results.md`
4. `docs/hl_fq_random_weather_8seed_results.pptx`

PPT 作为阶段记录即可，简洁呈现：

- 数据源与是否重下载；
- fitting weather；
- `.CLI` / WGEN / weather-seed pool；
- coverage gate；
- 8-seed 训练完成度；
- historical vs random 核心结果。

报告主体用中文；文件名、路径、变量名、字段名和代码块保持英文。

---

# 十三、结果目录与版本隔离

所有新结果使用新的独立版本目录，不覆盖：

- 005 historical-weather baseline；
- 006/007 HL seed5 diagnostics；
- YC 既有结果；
- 原始 `.WTH`、checkpoint 和配置。

建议新根目录：

`results/hl_fq_random_weather_8seed/`

按站点、weather generation、training、validation、analysis、figures 分层保存。

---

# 十四、停止条件

出现以下任一情况立即停止后续阶段并报告，不要强行进入 PPO：

1. fitting weather 无法建立可信 provenance；
2. 存在无法合理补齐的关键变量缺口；
3. `.CLI` 生成路径无法确认与 YC 一致；
4. WGEN 不可复现；
5. random weather 存在明显物理异常；
6. runtime 没有真正读取指定 random weather；
7. climate/runtime gate 按 YC 冻结规则不允许继续；
8. reward / mask / IC / training split 被意外改变。

不要为了“跑出结果”绕过质量门禁。

---

# 十五、Git 与 GitHub 备份

完成每个可独立复核阶段后检查 `git status`。

至少备份：

- `prompts/008_hl_fq_wgen_random_weather_8seed.md`
- 新增天气处理脚本；
- fitting-weather provenance / QC；
- `.CLI` 文件及生成记录；
- weather-seed manifest；
- random-weather QA；
- 新配置；
- `docs/` 下 Markdown 与 PPTX；
- 核心 machine-readable analysis；
- 绘图脚本。

不要提交大型缓存、临时 DSSAT runtime 文件或无关产物。

建议 commit 分阶段：

1. `audit HL FQ weather sources for WGEN`
2. `build HL FQ WGEN weather pools`
3. `run HL FQ random-weather 8-seed PPO`

成功后 push 到当前 GitHub remote；若 push 失败，保留本地提交并在报告中记录原因。

---

# 十六、最终终端摘要

最终至少输出：

```text
HL weather source audit: REUSE_EXISTING / RECONSTRUCT_REQUIRED / BLOCKED
FQ weather source audit: REUSE_EXISTING / RECONSTRUCT_REQUIRED / BLOCKED
HL fitting period: ...
FQ fitting period: ...
HL CLI generated: YES / NO
FQ CLI generated: YES / NO
HL WGEN training pool: x/80
HL WGEN held-out pool: x/20
FQ WGEN training pool: x/80
FQ WGEN held-out pool: x/20
HL climate coverage: PASS / PARTIAL / FAIL
FQ climate coverage: PASS / PARTIAL / FAIL
HL runtime smoke: PASS / FAIL
FQ runtime smoke: PASS / FAIL
HL PPO seeds completed: x/8
FQ PPO seeds completed: x/8
HL historical-vs-random comparison generated: YES / NO
FQ historical-vs-random comparison generated: YES / NO
reward modified: NO
action mask modified: NO
IC modified: NO
validation years modified: NO
Git commit: ...
Git push: PASS / FAIL / NOT_ATTEMPTED
```

最终总判断使用：

- `READY_FOR_RANDOM_WEATHER_COMPARISON`
- `PARTIAL_RANDOM_WEATHER_RESULTS`
- `STOPPED_AT_WEATHER_QC`
- `STOPPED_AT_RUNTIME_GATE`
- `BLOCKED_BY_DATA_PROVENANCE`

不得在证据不足时给出更强结论。
