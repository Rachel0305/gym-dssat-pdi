# Codex Prompt：运行 HL、FQ 的 8-seed 结果并绘图，对照 YC 判断策略年际变化情况

## 任务目标

当前 YC 站点已经有多 seed 结果和对应图。下一步请对 **HL** 和 **FQ** 两个站点执行与 YC 同口径的多 seed 运行与结果整理，核心目的是回答：

> HL、FQ 在不同 PPO seed 下的表现如何？它们在不同验证年份中的水氮管理措施，是否像 YC 一样出现“多年几乎一致”的情况？

本任务重点是：

1. 对 **HL** 和 **FQ** 都运行 **8 个 PPO seeds**；
2. 对每个站点分别汇总 8 个 seed 的结果；
3. **像 YC 一样**，把每个 seed 的结果图都画出来；
4. 检查不同年份的管理策略是否一致，以及这种现象是否在不同 seed 上重复出现；
5. 暂不修改 reward、action mask、动作空间和站点既定输入配置。

---

## 一、冻结原则

1. **不要修改奖励函数。**
   - 必须沿用当前已经冻结、并与 SY / LC / YC 保持一致的 reward contract。
   - 开始运行前先审计 HL、FQ 的实际生效 reward 配置，确认没有站点特异改动。

2. **不要修改动作空间和 action mask。**
   - 必须沿用当前正式冻结的水氮联合动作空间与管理安全约束。
   - 重点核对并记录以下规则是否生效：
     - DAP ≤ 30：累计灌溉 ≤ 75 mm
     - DAP ≤ 60：累计灌溉 ≤ 150 mm
     - DAP ≤ 90：累计灌溉 ≤ 195 mm
     - 全季灌溉上限 ≤ 240 mm
     - 全季施氮上限 ≤ 250 kg/ha
     - 最短管理间隔 7 d
   - 如果正式冻结配置中的具体实现与上述口径略有差异，以实际冻结配置为准，并在报告中说明。

3. **不要修改站点输入。**
   - HL、FQ 必须使用各自已经冻结/正式采用的站点输入：
     - soil
     - cultivar
     - IC
     - 训练天气来源
     - 训练年份
     - 验证年份
   - 不得为了和 YC 完全一致而替换为 YC 的站点输入。

4. **不要重新优化 YC。**
   - YC 保持现有结果不变，只作为对照。
   - 本任务不重跑 YC，除非在整理图表或统一统计口径时确有必要读取 YC 现有结果。

5. **本轮允许多 seed，但仅限 HL 和 FQ。**
   - 不扩展到更多站点。
   - 不做新的算法结构改动。

---

## 二、PPO seeds 设置

请对 **HL** 和 **FQ** 各运行 **8 个 PPO seeds**。

### seed 列表

- 如果项目中已经存在明确的标准 8-seed 列表，则严格沿用该列表；
- 如果没有明确冻结列表，则默认使用：

`0, 1, 2, 3, 4, 5, 6, 7`

报告中必须明确写出最终实际使用的 seed 列表。

---

## 三、运行前配置审计

在训练前，分别对 HL、FQ 做配置审计，并输出清晰表格。

至少核对：

- site
- PPO algorithm
- PPO seed list
- total timesteps
- reward definition / reward contract
- action space
- action mask rules
- irrigation limits
- nitrogen limits
- minimum management interval
- IC mode
- soil input
- cultivar input
- training weather source
- training years / weather pool
- validation years
- checkpoint selection rule

### 要求

1. 优先复用已有正式配置和现有脚本。
2. 不得复制 YC 配置后仅改站点名而忽略站点输入差异。
3. 如果 HL 或 FQ 缺少可运行的正式配置：
   - 先追溯 SY / LC / YC 当前冻结配置的继承关系；
   - 在保持相同 reward 和 action-mask contract 的前提下构造站点配置；
   - 所有新增配置必须保存并记录来源。
4. 如果关键配置无法确认，**停止该站点运行**，报告缺失项，不允许猜测。

---

## 四、HL、FQ 训练

请分别对两个站点运行 8 个 seeds：

- HL：8 个 PPO seeds
- FQ：8 个 PPO seeds

训练步数必须与当前主实验正式冻结标准一致。

如果当前正式 checkpoint 标准为 `100K environment steps`，则：

- 每个 seed 都训练到 `100K environment steps`；
- 不因个别 seed 表现好坏而提前停止；
- 不额外继续训练到更高步数，除非正式冻结 protocol 本身明确要求如此。

每个 seed 至少保存：

- 完整 config snapshot
- training log
- checkpoint
- evaluation outputs
- episode-level summary
- action records

---

## 五、独立年份评估

对 HL、FQ 的每个 seed，使用各自正式的独立验证年份逐年评估。

若当前正式 protocol 为 2014–2023，则按 2014–2023 执行；
如果站点实际可用验证年份不同，则以现有站点数据和正式 protocol 为准，不得人为补造年份。

每个验证年份至少输出：

- grain yield
- total irrigation
- total N fertilizer
- irrigation event count
- N application event count
- NUE
- WUE（如果当前项目正式指标中已有）
- reward / return（如果当前评估流程已有）
- 每次灌溉的 DAP、amount
- 每次施氮的 DAP、amount
- 完整 action sequence

---

## 六、核心诊断 1：每个 seed 的逐年管理策略是否一致

这是本任务的核心之一。

请分别对 HL、FQ 的 **每一个 seed** 做以下分析：

1. 将每个验证年份的完整水氮 action sequence 标准化整理；
2. 比较不同年份之间：
   - 灌溉日期是否完全一致；
   - 灌溉量是否完全一致；
   - 施氮日期是否完全一致；
   - 施氮量是否完全一致；
   - 完整联合动作序列是否完全一致；
3. 按 seed 给出以下分类之一：

### A. `YEAR_SPECIFIC_POLICY`
不同年份存在明确的管理措施差异。

### B. `MOSTLY_STABLE_WITH_VARIATION`
主体策略类似，但至少部分年份在时间或用量上发生变化。

### C. `IDENTICAL_ACROSS_YEARS`
所有验证年份的完整管理措施完全一致，类似当前 YC 现象。

### 注意

- 不要只根据总灌溉量 / 总施氮量判断；
- 必须比较逐次 management events 和完整 action sequence；
- 如果总量相同但日期不同，仍属于存在年际变化。

---

## 七、核心诊断 2：同一站点跨 seed 的表现是否稳定

请分别对 HL、FQ 汇总 8 个 seeds 的结果，至少回答：

1. 8 个 seeds 的 yield / irrigation / N / NUE 分布如何？
2. 不同 seeds 的完整管理策略是否相近？
3. 是否只有个别 seed 出现“所有年份完全一致”，还是多数 seeds 都这样？
4. 该站点的多 seed 结果是否显示：
   - 较稳定；
   - 有明显 seed 敏感性；
   - 或出现分化（例如部分 seed 固定策略，部分 seed 年际变化）。

建议为每个站点给出站点层面的分类，例如：

- `SEED_STABLE`
- `SEED_SENSITIVE`
- `MIXED_SEED_BEHAVIOR`

如果证据不足，不要强行下结论。

---

## 八、绘图要求：像 YC 一样，把每套 seed 的结果图画出来

请对 HL、FQ **分别绘制与 YC 同口径的图**。

原则：

1. **尽量复用 YC 现有绘图脚本和版式**；
2. HL、FQ 的图应尽量与 YC 可直接对照；
3. 如果 YC 现有结果图不止一种，请尽量全部复用到 HL、FQ；
4. 如果某些图因数据结构差异无法直接复用，必须说明原因。

### 至少需要输出的图

对于 **每个站点**：

#### 1）8 个 seed 的逐年结果图
至少包含：
- yield
- total irrigation
- total N fertilizer
- NUE
- WUE（如有）

可以按 seed 分图，或按指标分图，但必须能清楚看到 **每个 seed 在各验证年份上的表现**。

#### 2）8 个 seed 的管理措施图
至少要能看到：
- 每个 seed 在不同年份的灌溉事件
- 每个 seed 在不同年份的施氮事件
- 或者等价的 action-sequence 可视化

#### 3）seed 间汇总图
例如：
- 8 个 seed 的指标箱线图 / 散点图 / 条形图
- 各 seed 的年际策略分类结果图表

### 图文件要求

- 保存为常见静态格式（如 `.png` / `.pdf`），路径放入报告；
- 文件名使用英文小写加下划线；
- 图标题、坐标轴、图例尽量统一口径；
- 不得手工改图数据。

---

## 九、与 YC 的对照

在不重跑 YC 的前提下，使用现有 YC 正式结果做描述性对照。

制作表格至少包含：

| Site | Seed | Validation years | Year-to-year action variation | Classification |
|---|---:|---|---|---|
| YC | existing | existing | existing result | existing status |
| HL | each seed | actual | result | A/B/C |
| FQ | each seed | actual | result | A/B/C |

并再做站点层面的汇总表，例如：

| Site | Number of seeds | Count of A | Count of B | Count of C | Station-level note |
|---|---:|---:|---:|---:|---|
| YC | existing | existing | existing | existing | existing |
| HL | 8 | ? | ? | ? | ... |
| FQ | 8 | ? | ? | ? | ... |

重点回答：

> YC 的“多年管理措施完全一致”现象，是否也在 HL、FQ 中普遍出现？

### 解释边界

- 如果 HL / FQ 大多数 seeds 存在年际动作变化：
  - 只说明 YC 的一致策略不是所有站点的普遍现象；
  - 不直接宣称 YC 的固定策略一定正确或最优；
  - 可以把 YC 作为站点特异现象，留到 Discussion。

- 如果 HL / FQ 也有很多 seeds 呈现 `IDENTICAL_ACROSS_YEARS`：
  - 标记为需要进一步诊断；
  - 下一步再检查 observation、policy sensitivity、mask、天气输入等因素；
  - 本任务中不要擅自修改模型。

---

## 十、本轮明确不做的事情

1. 不修改 reward；
2. 不修改 action mask；
3. 不修改动作空间；
4. 不重新优化 YC；
5. 不开展新的算法结构改动；
6. 不为了让某个 seed 更好看而挑选 checkpoint；
7. 不为了让 HL/FQ 表现更好而做站点特异调参；
8. 不把跨站点结果说成可以替代所有 seed robustness 分析；
9. 不开发新的 WGEN 方法，除非站点既定正式配置本身要求使用现有 WGEN 流程。

---

## 十一、结果报告

在 `docs/` 下生成中文 Markdown 报告，文件名建议：

`docs/hl_fq_8seed_cross_site_policy_check.md`

报告至少包含：

1. 任务目的
2. HL/FQ 配置审计
3. seeds 列表与训练是否成功
4. 各 seed 独立年份评估结果
5. 各 seed 每年水氮管理措施
6. 各 seed 年际 action sequence 对比
7. 站点内跨 seed 汇总
8. 结果图索引与简要说明
9. 与 YC 的描述性对照
10. 是否普遍出现“所有年份完全一致”的现象
11. 当前能得出的结论
12. 当前不能得出的结论
13. 下一步建议

关键结论必须写得非常明确，例如：

- `HL seed 0: YEAR_SPECIFIC_POLICY`
- `HL seed 1: IDENTICAL_ACROSS_YEARS`
- `FQ seed 5: MOSTLY_STABLE_WITH_VARIATION`
- `HL station-level assessment: MIXED_SEED_BEHAVIOR`
- `FQ station-level assessment: SEED_STABLE / SEED_SENSITIVE / MIXED_SEED_BEHAVIOR`

但报告主体使用中文。

---

## 十二、机器可读结果

在合适的 `results/` 子目录保存机器可读输出，至少包括：

- per-seed per-year metrics CSV/JSON
- per-seed per-year action events CSV/JSON
- normalized action sequence comparison
- station-level seed summary CSV/JSON
- configuration snapshot
- run metadata
- checkpoint path / hash（如果现有流程支持）
- 图文件索引清单

文件名使用英文小写加下划线。

---

## 十三、Git 与 GitHub 备份

完成并通过基本完整性检查后：

1. 检查 `git status`；
2. 仅提交本任务新增或明确修改的文件；
3. 不提交大型临时文件、缓存或无关运行产物；
4. 至少备份：
   - 新增/修改的 config
   - `docs/hl_fq_8seed_cross_site_policy_check.md`
   - 关键机器可读结果
   - 图文件或图索引
   - 必要脚本修改
5. commit message 建议：

   `run HL FQ 8-seed cross-site policy check`

6. push 到当前项目已配置的 GitHub remote；
7. 如果 push 失败，不得删除本地结果；在报告末尾记录失败原因。

---

## 十四、最终终端摘要

任务结束后在终端给出简洁摘要，至少包含：

- HL training seeds completed: `x/8`
- FQ training seeds completed: `x/8`
- HL station-level assessment: `...`
- FQ station-level assessment: `...`
- HL identical-across-years seeds: `n/8`
- FQ identical-across-years seeds: `n/8`
- YC modified: NO
- reward modified: NO
- action mask modified: NO
- docs generated: YES / NO
- plots generated: YES / NO
- git commit: `<hash or NONE>`
- git push: PASS / FAIL / NOT_ATTEMPTED

最后给出一句总判断：

> `CROSS_SITE_MULTI_SEED_DIAGNOSIS = ...`

可选值：

- `YC_APPEARS_MORE_SITE_SPECIFIC`
- `IDENTICAL_POLICY_ALSO_COMMON_AT_HL_FQ`
- `MIXED_RESULT`
- `BLOCKED_BY_CONFIGURATION_OR_RUNTIME_ERROR`

如果证据不足，不要选择过强结论。
