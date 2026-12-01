# Codex 任务：单站点 Daily State-Feedback Controller + NSGA-II 可行性验证（Demo，非正式论文实验）

## 0. 任务性质声明（必须先读）

本任务是 **proof-of-concept demo**，目的仅为验证一条技术链是否能跑通：

> 外部 daily state-feedback controller（逐日读取胁迫状态、独立决定水/氮管理动作）
> + NSGA-II（自动标定 controller 参数）
> + DSSAT
> → 能否产生合理的、随生育期胁迫状态动态触发的水氮管理方案，以及合理的产量-资源 Pareto trade-off。

**本次 demo 不需要证明、也不要在报告中声称证明了以下任何一项：**

1. 该方法适用于全部五站点（本次只做单站点）；
2. 该方法优于课题组已发表的 NSGA-III 全国/全国县域框架（Yin et al. 2026, *Agricultural Systems*；Zhang et al. 2026, *Agricultural and Forest Meteorology*）；
3. 该方法优于已有 PPO 结果；
4. 水氮联合触发（本次水、氮两个 controller 彼此独立，不耦合）；
5. 跨年份/跨气象年的泛化能力（本次只用单一或少量年份做 smoke test，不做 held-out 验证）。

如果最终报告或 PPT 中出现以上任何一条结论性表述，视为超出本任务范围，需要删除或改写为"尚待正式实验验证"。

**本次 demo 真正的成功判据是以下五条，不是"打赢 farmer/expert"：**

```text
① daily controller 确实逐日读取状态并做出响应
② action 确实被 DSSAT 正确接收并执行
③ 改变 threshold 等参数会导致明显不同的管理行为
④ 不同 controller 参数组合会形成不同的 yield-N-water trade-off
⑤ NSGA-II 能找到一个正常展开（非退化、非全部挤在一点）的 Pareto front
```

这五条全部成立，demo 即算成功。若同时 balanced solution 相对 farmer/expert 有资源节约，是额外收获，不是及格线。

---

## 1. 开工前必须先做的审计

不要直接写 controller 代码或启动 DSSAT 批量运行。先完成以下审计并输出审计文档：

1. 确认现有五站点（SY/HLA/YC/FQ/LC）目录结构、gym-dssat-pdi 环境配置、Docker 启动方式。

2. **站点与年份（site-year）选择审计**——这不是简单选一个站点，而是要选一个"同时具备水胁迫和氮胁迫可决策信号"的 site-year。对候选站点（优先级 YC → HLA → FQ；SY/LC 已有 PPO 成功结果，明确不选）的历史日志，逐年输出 `SWFAC` 和 `NSTRES` 的分布统计：

   ```text
   min, P05, P25, median, P75, P95, max
   stress-active days（即处于明显胁迫状态的天数占比）
   ```

   判断标准：
   - 排除长期贴近 0、长期贴近 1、或长期不变的 site-year（这类年份对应的 controller 无发挥空间）；
   - 排除已知数据异常（参考此前发现的 HLA2010 类似问题）；
   - **优先选择水胁迫和氮胁迫都出现过明显波动、且不是全季极端胁迫的 site-year**——这是本次审计的核心目的，不是简单确认"数据没有明显病态"。
   - 输出结论：选定的 site-year 及理由；如果没有单一年份同时满足两者，说明取舍（例如优先保证氮胁迫信号，水胁迫信号弱一些也可接受，但要明确记录）。

3. 确认该站点当前使用的施氮控制方式：
   - 检查 DSSAT/gym-dssat-pdi 当前配置里，氮肥管理是走**指定日期施肥（fertilizer management by date/DAP）**，还是启用了**基于氮胁迫阈值的自动施肥例程（historical automatic N routine，参数如 NMTHR/NAMNT）**。
   - 如果自动施肥例程存在但从未在本项目中验证过是否正常工作，明确记录："DSSAT 历史上提供氮胁迫触发的自动施肥例程，但该例程在当前 DSSAT-gym-DSSAT 实现中未经验证/不可靠，因此本任务实现并显式验证一个外部氮反馈 controller"。**不要写"DSSAT 没有自动施氮"这种不准确的说法。**
   - 确认灌溉侧：该站点是否已有可用的 AUTOIRR（自动灌溉）配置作为潜在参照，本次 demo 不强制要求对比它，但审计时记录其是否可用。

4. 确认 `SWFAC`、`NSTRES`、`DAP` 在当前环境输出中的实际语义、取值范围和方向（值越小/越大代表胁迫越严重，不允许凭印象假设，必须从代码或输出验证）。

5. 确认现有农民/专家实测数据（如果该站点有）中的施氮、灌溉总量和产量，作为后续**外部参照展示**——注意：这组实测数据本次只用于最终结果展示和讨论，**不用于设定优化约束**（见第 5.3 节）。

6. **确认 basal / pre-season management**：检查播种前/播种时是否存在固定基肥、播前灌溉或其他所有 candidate 共享的固定投入；记录其数值、来源、是否计入最终 `total_nitrogen / total_irrigation`，并确认不同 scenario 不会隐含使用不同初始管理条件。

7. 输出审计文档到 `docs/`，再进入下一步。

---

## 2. 实验目录

```text
experiments/0XX_yc_feedback_controller_demo/
├── configs/
├── scripts/
├── src/
├── results/
├── logs/
└── README.md
```

编号自动选择当前仓库下一个未占用的实验编号（不要覆盖 04X 系列或更早实验），在 README 中说明选用的编号和原因。

---

## 3. Controller 设计（水氮独立，不耦合）

### 3.1 参数总览（必须明确：总共 12 个参数，demo 阶段只优化其中 8 个）

**Nitrogen controller（6 个参数，4 个优化 + 2 个固定）：**

```text
n_threshold          # 优化 — NSTRES 阈值（触发施氮的胁迫程度）
n_dose               # 优化 — 单次施氮量 (kg N/ha)
n_min_interval_days  # 优化 — 最小施氮间隔
n_season_budget      # 优化 — 季节施氮总预算 (kg N/ha)
n_start_dap          # 固定 — 施氮允许窗口下限（宽泛的农艺安全边界，不是专家节点）
n_stop_dap           # 固定 — 施氮允许窗口上限（同上）
```

**Irrigation controller（6 个参数，4 个优化 + 2 个固定）：** 结构相同，替换为 `water_threshold / irrigation_dose / irrigation_min_interval_days / irrigation_season_budget / irrigation_start_dap（固定）/ irrigation_stop_dap（固定）`。

**合计：12 个参数，8 个纳入 NSGA-II 优化，4 个 start/stop 窗口参数固定。**

固定的 start/stop 窗口必须设置得**足够宽**（例如"播种后一周到成熟前一周"这类宽泛的农艺安全边界，仅用于防止在播种当天或成熟后乱触发动作），**不允许把窗口收窄到接近专家推荐的具体施肥/灌溉节点**——否则"自由时机决策"这个设计初衷会名存实亡，变相退化成固定日历。

### 3.2 决策逻辑

```python
if (
    n_start_dap <= dap <= n_stop_dap
    and nstres_indicates_stress(nstres, n_threshold)  # 方向已在审计中确认，不臆测
    and days_since_last_n >= n_min_interval_days
    and cumulative_n + n_dose <= n_season_budget
):
    apply_n = n_dose
else:
    apply_n = 0
```

灌溉侧逻辑结构相同，替换对应变量。

### 3.3 Basal / pre-season management 归属（必须在运行前明确）

必须明确区分：

```text
fixed pre-plant / basal management
vs
controller-controlled in-season management
```

重点检查并记录：

1. 播种前或播种时是否存在固定基肥（basal N）；
2. 是否存在播前/播种期固定灌溉；
3. 这些固定投入是否在 farmer / expert / feedback candidate 之间保持一致；
4. 最终 `total_nitrogen` / `total_irrigation` 统计是否包含这些固定投入。

如果基肥固定，则：

```text
total_nitrogen = fixed_basal_n + sum(controller_n_actions)
```

所有 controller candidate 必须使用完全相同的 `fixed_basal_n`，不得通过遗漏基肥让 feedback scenario 人为表现成“少施氮”。

若播前灌溉固定，则同理：

```text
total_irrigation = fixed_preseason_irrigation + sum(controller_irrigation_actions)
```

如果现有项目中基肥/播前灌溉已经由实验文件隐含写入，也必须在 audit 文档和 README 中显式记录其数值和来源。

**不同 scenario 不允许隐含使用不同的初始施肥/灌溉条件。**

---

## 4. 参数搜索空间

### 4.1 阈值范围——实际分布是“锚点”，不是硬边界

`n_threshold` 和 `water_threshold` 的搜索区间，必须先参考该 site-year 在现有 baseline / historical management 下的 NSTRES/SWFAC 分布统计（P05–P95、min/max 等）来确定合理量级，**确保搜索区间和已有状态分布有实质重叠**。

但必须注意：**controller 改变水氮管理后，NSTRES/SWFAC 本身的分布也会改变。** 因此，baseline 状态分布只能作为搜索范围的“锚点”，不能直接把 P05–P95 当作最终硬边界，也不能因为某个阈值在 baseline 轨迹中没有出现，就自动排除。

最终阈值范围应满足：

1. 以 baseline/historical state distribution 为中心确定主要搜索区域；
2. 在合理范围内向两侧适度扩展，允许 controller 产生新的状态轨迹；
3. 不超过 DSSAT 变量的物理/数值有效范围；
4. 第一轮运行后检查是否有大量 candidate 永不触发或几乎每天触发；如存在，应先诊断搜索范围是否过窄/过宽，再决定是否调整；
5. 所有范围调整必须写入 run log，不能根据结果“偷偷改”。

仅当审计阶段确实拿不到可用分布数据时，才使用以下 fallback（并在报告中注明这是 fallback，非站点实际分布推导）：

```text
n_threshold:               continuous [0.02, 0.50]
water_threshold:           continuous [0.20, 0.90]
```

`dose`、`interval`、`budget` 的候选值范围，优先从该站点农民/专家实测数据、现有 PPO 动作空间边界中自动统计，输出到：

```text
configs/parameter_space_audit.csv
```

字段至少包含：`site, expert_total_n, expert_total_irrigation, max_single_n, max_single_irrigation, current_n_budget, current_irrigation_budget`。

如资料不足，fallback：

```text
n_dose:                     discrete   [10, 20, 30, 40, 50, 60]
n_min_interval_days:        integer    [3, 14]
n_season_budget:            discrete   [100, 150, 200, 250, 300]

irrigation_dose:             discrete   [5, 10, 15, 20, 25, 30, 40]
irrigation_min_interval:     integer    [3, 14]
irrigation_season_budget:    discrete   [60, 90, 120, 150, 180, 240]
```

### 4.2 混合变量类型处理（必须明确处理，不能简单当连续变量搜索）

8 个待优化参数中，变量类型混合：

```text
continuous: n_threshold, water_threshold
integer:    n_min_interval_days, irrigation_min_interval_days
discrete（离散选项集合，非连续区间）: n_dose, n_season_budget, irrigation_dose, irrigation_season_budget
```

**必须使用支持 mixed-variable optimization 的编码/采样/交叉/变异算子**（例如 pymoo 的 mixed-variable 支持，需显式配置对应的 sampling/crossover/mutation 算子），**不允许把离散选项集合（如 dose 的 6 个合法值）当作连续区间搜索后简单四舍五入**——这会导致大量重复候选、搜索效率降低，且可能引入系统性偏差。实现前先确认所用优化库的 mixed-variable 支持方式，并在 README 中记录采用的具体配置。

---

## 5. 多目标优化

### 5.1 目标（只保留 3 个，不要在 demo 阶段加 NUE/WUE/GHG 等派生指标作为优化目标——这些可以从结果事后计算）

```text
Objective 1: maximize grain_yield
Objective 2: minimize total_nitrogen
Objective 3: minimize total_irrigation
```

### 5.2 算法与规模

使用 NSGA-II（不是 NSGA-III——3 个目标不需要 reference-point 机制，且这是 demo 阶段，追求跑通而非追求算法先进性）。

Python 优先检查现有环境是否已有 `pymoo` 或类似包；如需新增依赖，先确认不会破坏现有 gym-DSSAT 环境，记录新增依赖。

Demo 规模（第一轮）：

```text
population_size: 32
generations: 20
optimizer_seeds: 1
```

如果这一轮能正常产生向外扩展的 Pareto front（不是所有解挤在一个点、不是明显退化），再跑一次稍大规模确认稳定性：

```text
population_size: 40
generations: 30
```

**不需要多 seed 稳健性检验**——这是 demo 阶段明确排除的验证项，但在最终报告和 PPT 中必须注明："本次仅使用单一 optimizer seed，尚未评估跨 seed 稳健性"。

### 5.3 约束——必须使用同一 DSSAT 环境下的模拟参照值，不能直接用实测值

```text
grain_yield >= 0.97 * reference_yield
```

**`reference_yield` 必须是在同一 DSSAT/gym-dssat-pdi 环境下、使用该站点农民/专家管理方案模拟得到的产量，而不是田间实测产量。** 实测产量和模型模拟产量之间可能存在系统性偏差（模型偏高或偏低），直接用实测值卡模拟结果的约束，会让约束松紧完全取决于未知的模型偏差方向，而不是真实的资源节约效果。

田间实测数据（如审计阶段找到）**仅用于第 6.3 节结果展示中的外部参照对比和最终讨论**，不进入优化约束或目标函数。

### 5.4 Candidate-level sanity checks（每个候选解运行后必须自动检查）

每个 NSGA-II candidate 完成 DSSAT 运行后，必须先通过以下自动一致性检查，**通过后才能进入 Pareto ranking**：

```text
1. total_controller_n <= n_season_budget
2. total_controller_irrigation <= irrigation_season_budget
3. 相邻施氮事件间隔 >= n_min_interval_days
4. 相邻灌溉事件间隔 >= irrigation_min_interval_days
5. 所有施氮动作均发生在 n_start_dap ~ n_stop_dap 内
6. 所有灌溉动作均发生在 irrigation_start_dap ~ irrigation_stop_dap 内
7. sum(daily_nitrogen_actions) == reported_controller_n（允许浮点误差）
8. sum(daily_irrigation_actions) == reported_controller_irrigation（允许浮点误差）
9. total_nitrogen == fixed_basal_n + reported_controller_n（若存在固定基肥）
10. total_irrigation == fixed_preseason_irrigation + reported_controller_irrigation（若存在固定播前灌溉）
11. DSSAT 正常完成、产量不是 NaN/异常 sentinel 值
```

若任一检查失败：

```text
candidate_status = invalid
candidate_invalid_reason = <明确原因>
```

该 candidate：

- 保留完整日志；
- 不删除；
- **不得参与 Pareto front、balanced solution 或结果统计**；
- 在结果汇总中统计 invalid candidate 数量和原因分布。

如果 invalid candidate 比例异常偏高，优先排查 action delivery、累计量统计、预算逻辑和 DSSAT run status，不要直接增加种群/代数。

---

## 6. 必须产出的四样东西

### 6.1 Pareto front 图

`grain_yield` vs `total_nitrogen`，用点的大小或颜色映射 `total_irrigation`。同时保存对应 CSV（每个候选解的完整 controller 参数 + yield/N/irrigation 结果）。

### 6.2 Daily management trajectory 图 + 逐日决策日志（本次 demo 最重要的产出）

对选中的代表性解（第 6.3 节的 balanced solution），画出：

```text
横轴：DAP
纵轴：SWFAC / NSTRES 逐日数值
标注：当天是否触发了灌溉/施肥动作
```

**同时必须保存逐日决策日志 CSV**（不能只有图），字段至少包含：

```text
DAP, SWFAC, NSTRES,
water_threshold, n_threshold,
water_stress_condition, n_stress_condition,     # 阈值判断是否满足
water_interval_ok, n_interval_ok,                # 间隔判断是否满足
water_budget_ok, n_budget_ok,                    # 预算判断是否满足
irrigation_action, nitrogen_action,              # 当天实际动作
cumulative_irrigation, cumulative_n
```

保存路径：`results/balanced_solution_daily_decision_trace.csv`

**这份日志的作用：当某天胁迫已经达到阈值但没有触发动作时，能立刻从日志中看出是间隔不够还是预算用完，而不是重新陷入"controller 是不是又坏了"的排查循环。** 这张图和这份日志的核心目的，是直接证明 controller 是逐日响应真实胁迫状态做决策，而不是变相优化出了一张固定日历。

### 6.3 一个 balanced solution 的对比表

**选择规则必须预先写死，禁止在跑完结果后凭感觉挑一个"看起来更均衡"的点。** 具体规则：

对满足第 5.3 节产量约束的所有 Pareto feasible solutions，做以下归一化（三项均调整为"越小越好"）：

```text
yield_norm = (yield_max - yield) / (yield_max - yield_min)
n_norm     = (N - N_min) / (N_max - N_min)
water_norm = (W - W_min) / (W_max - W_min)
```

计算每个解到理想点 (0,0,0) 的欧氏距离：

```text
d = sqrt(yield_norm^2 + n_norm^2 + water_norm^2)
```

选取 `d` 最小的解作为 balanced solution。

与审计阶段拿到的农民/专家实测数据做对比展示（这里才是实测数据发挥作用的地方）：

```text
                Yield      N        Irrigation
Farmer/Expert   ...        ...      ...
Feedback demo   ...        ...      ...
```

并计算相对变化百分比。**数字以真实运行结果为准，不要预设或估计。**

### 6.4 Controller 参数表

```text
n_threshold      = ...
n_dose            = ...
n_min_interval    = ...
n_season_budget   = ...
n_start_dap       = ...（固定值）
n_stop_dap        = ...（固定值）

water_threshold   = ...
irrigation_dose    = ...
irrigation_min_interval = ...
irrigation_season_budget = ...
irrigation_start_dap = ...（固定值）
irrigation_stop_dap  = ...（固定值）
```

这张表用于向导师说明"算法搜的是规则参数，不是逐日动作本身"，并明确区分哪些是优化出来的、哪些是固定的农艺安全边界。

### 6.5 可选：同一套 θ* 跨年份 action-timing 演示（组会前有余力再做）

如果 balanced solution 已经成功得到，且仓库中该站点存在另一个可正常运行的气象年份，则做一个**低成本、非正式的 state-responsiveness illustration**：

1. 固定 balanced solution 的全部 controller 参数 `θ*`；
2. **不重新运行 NSGA-II、不重新调参**；
3. 仅替换为同一站点另一个年份的天气/环境输入；
4. 跑一次 DSSAT + controller；
5. 对比两个年份的：
   - SWFAC/NSTRES trajectory；
   - irrigation event timing；
   - nitrogen event timing；
   - event counts 和累计投入（仅作描述，不作为泛化结论）。

建议输出：

```text
results/illustrative_cross_year_action_timing.csv
results/illustrative_cross_year_action_timing.png
```

如果同一套 `θ*` 在两个年份中因为状态不同而自然产生不同的管理时机，这张图用于向导师直观说明：

> controller 不是在执行固定日历，而是在相同规则下根据当年作物-土壤状态改变 action timing。

**重要：这不是 held-out generalization validation。**

PPT / Markdown 中必须明确标注：

```text
Illustrative state-responsiveness check only.
No re-optimization was performed.
This result is not used to claim cross-year generalization or robustness.
```

如果时间不足、第二年份无法正常运行，直接跳过本节，不影响 demo 是否成功。

---

## 7. 禁止事项

1. 不允许只挑好看的 optimizer seed（本次只有 1 个 seed，不存在这个问题，但正式实验阶段适用）。
2. 不允许在跑完结果后才决定 balanced solution 的选择规则——规则必须按第 6.3 节预先定义并严格执行。
3. 不允许把这次 demo 的结果包装成"已验证优于 PPO/优于组内 NSGA 方法/五站点通用"——参见第 0 节的范围声明和成功判据。
4. 不允许覆盖已有实验目录（04X 系列或更早）。
5. 不允许把 debug 结果混入正式 demo 结果目录。
6. 不允许删除失败的运行记录，失败也要保留 status/reason。
7. 不允许只保存图不保存原始 CSV / 决策日志。
8. 不允许用田间实测产量直接设定优化约束（必须用同一 DSSAT 环境下的模拟参照值，见第 5.3 节）。
9. 不允许把离散参数（dose/budget）当连续变量搜索后简单取整（见第 4.2 节）。
10. 不允许把 start/stop 窗口收窄到接近专家推荐节点（见第 3.1 节）。
11. 不允许把 baseline 年份的 P05–P95 状态分布直接当作阈值搜索的绝对硬边界（见第 4.1 节）。
12. 不允许遗漏或重复统计固定基肥 / 播前灌溉（见第 3.3 节）。
13. 未通过 candidate-level sanity checks 的 candidate 不允许进入 Pareto ranking（见第 5.4 节）。
14. 第 6.5 节跨年份演示不允许被描述为“已验证跨年份泛化”。

---

## 8. 实验记录

在 `docs/` 生成：

```text
docs/[日期]_yc_feedback_controller_demo_audit.md      # 第1节审计结果，包括 site-year 选择理由和 SWFAC/NSTRES 分布统计
docs/[日期]_yc_feedback_controller_demo_results.md    # 结果与四样产出
```

结果文档开头必须包含第 0 节的范围声明和成功判据原文（复制过去），确保任何人后续读到这份文档时不会误解 demo 的验证范围。

---

## 9. 执行顺序

1. 完成第 1 节审计（含 site-year 选择、SWFAC/NSTRES 分布统计、施氮方式确认），输出审计文档，**在审计确认站点选择和 NSTRES/SWFAC 方向之前，不写 controller 代码**。
2. 新建实验目录。
3. 实现水、氮独立 controller，写基本单元测试（确认阈值/间隔/预算逻辑正确触发）。
4. 明确 basal / pre-season management 归属和统计方式（第 3.3 节），并写入 audit/README。
5. 根据审计结果确定阈值搜索区间（第 4.1 节；以历史分布为锚点但不死锁），确认 mixed-variable 优化配置（第 4.2 节）。
6. 实现 candidate-level sanity checks（第 5.4 节），先用少量手工 candidate 验证 invalid detection 正常。
7. 接入 NSGA-II（population=32, generations=20），跑通第一轮。
8. 检查 Pareto front 是否正常（有扩展、非退化）；若异常，先排查 controller 逻辑、胁迫变量方向、action delivery、sanity checks 或阈值搜索范围，不要急着换算法或加复杂度。
9. 确认正常后可选择性跑 population=40/generations=30 版本。
10. 生成第 6.1–6.4 节核心产出（含逐日决策日志）。
11. 如果时间和数据允许，执行第 6.5 节“同一 θ* 换年份、不重新优化”的 action-timing 演示；否则跳过。
12. 生成 docs 记录文档。
13. Git commit（若仓库允许，说明当前 branch/remote 状态；不强制 push）。
14. 最终汇报：审计结论（site-year 选择及理由）、basal/pre-season 处理方式、Pareto front 是否正常、invalid candidate 数量及原因、五条成功判据的逐条确认结果、balanced solution 相对农民/专家实测的变化、第 6 节产出文件路径、本次未验证的事项清单（复制第0节）。
