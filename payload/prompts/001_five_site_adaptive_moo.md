# Codex 任务：构建五站点通用的 DSSAT 水氮智能优化框架（MVP）

## 背景与目标

当前项目已经验证：现有 `PPO/DQN` 框架在不同站点上的表现差异很大，继续把主要精力投入到单一强化学习算法的跨站点泛化并不是当前最优路线。

本任务不再要求“同一个 policy 参数原样跨五个站点使用”，而是构建：

> **同一套优化方法、同一套决策结构、同一套评价流程，在五个站点分别自动得到 site-specific 最优水氮管理参数。**

第一阶段优先追求：
1. 五站点都能运行；
2. 方法统一；
3. 参数由算法自动搜索，不手工调每个站点；
4. 结果可解释；
5. 能和现有 `expert / farmer / dssat_auto / PPO` 基线公平比较；
6. 先得到可靠结果，再决定是否加入 surrogate model 增强 AI 属性。

建议第一版方法：

> **DSSAT + interpretable state-feedback controller + NSGA-III multi-objective optimization**

如果 `NSGA-III` 实现成本明显高于 `NSGA-II`，允许先用 `NSGA-II` 完成 smoke test，但正式实验优先实现 `NSGA-III`。

---

# 1. 开工前必须先审计现有项目

不要直接重写环境或大规模运行。

先阅读并整理现有代码，重点确认：

1. 五个站点目录、配置文件、年份与 crop cultivar。
2. 当前 DSSAT/gym-DSSAT step action 如何发送 `irrigation` 与 `nitrogen`。
3. 当前 external nitrogen controller、automatic irrigation、expert、farmer、null、PPO 的实现位置。
4. `NSTRES`、`SWFAC`、`DAP`、`ISTAGE`、累计灌溉、累计施氮等变量的实际语义、取值范围和方向。
5. 最终产量从哪个输出读取，单位是否统一。
6. 当前每站点已有的管理预算、单次施用上限、minimum interval。
7. 当前正式结果与 debug 结果分别在哪里，禁止混用。
8. 当前 Git 状态、remote 与 branch。

先输出审计结果，不要在审计未完成时全量跑五站点。

---

# 2. 新实验目录

优先新建：

```text
experiments/047_00_five_site_adaptive_moo/
```

建议结构：

```text
experiments/047_00_five_site_adaptive_moo/
├── configs/
├── scripts/
├── src/
├── results/
├── logs/
└── README.md
```

不要覆盖 `046_*` 及更早实验。

如仓库中已经存在 `047_00`，自动选择下一个未占用编号，并在记录中说明。

---

# 3. 第一版控制器设计

## 3.1 核心原则

控制器结构在五站点完全相同。

五站点允许得到不同的最优参数值。

每天由 DSSAT 状态触发水氮管理，不使用固定 calendar 作为唯一决策方式。

第一版只使用清晰、可解释、已有环境能够稳定读取的状态变量。

---

## 3.2 Nitrogen controller

候选参数：

```text
n_stress_threshold
n_dose
n_min_interval_days
n_season_budget
n_start_dap
n_stop_dap
```

逻辑示意：

```python
if (
    n_start_dap <= dap <= n_stop_dap
    and nstres >= n_stress_threshold
    and days_since_last_n >= n_min_interval_days
    and cumulative_n + n_dose <= n_season_budget
):
    apply_n = n_dose
else:
    apply_n = 0
```

注意：

- 必须先根据现有代码和 DSSAT/gym-DSSAT 输出确认 `NSTRES` 的方向。
- 如果当前项目中的 `NSTRES` 是“值越小胁迫越严重”，则反转判断。
- 不允许凭印象假定。

---

## 3.3 Irrigation controller

候选参数：

```text
water_stress_threshold
irrigation_dose
irrigation_min_interval_days
irrigation_season_budget
irrigation_start_dap
irrigation_stop_dap
```

逻辑示意：

```python
if (
    irrigation_start_dap <= dap <= irrigation_stop_dap
    and swfac <= water_stress_threshold
    and days_since_last_irrigation >= irrigation_min_interval_days
    and cumulative_irrigation + irrigation_dose <= irrigation_season_budget
):
    apply_irrigation = irrigation_dose
else:
    apply_irrigation = 0
```

同样必须先确认 `SWFAC` 实际方向。

---

# 4. 参数搜索空间

不要直接照抄下面数值。

第一优先级：从现有五站点 `expert / farmer / PPO action space / current budgets` 自动统计合理范围。

Codex 必须生成：

```text
configs/parameter_space_audit.csv
```

至少包含：

```text
site
expert_total_n
expert_total_irrigation
max_single_n
max_single_irrigation
current_n_budget
current_irrigation_budget
existing_n_action_values
existing_irrigation_action_values
```

然后基于五站点共同范围定义统一搜索空间。

如果现有资料不足，可使用以下 fallback 范围进行 smoke test：

```text
n_stress_threshold:        continuous [0.02, 0.50]
n_dose:                    discrete   [10, 20, 30, 40, 50, 60]
n_min_interval_days:       integer    [3, 14]
n_season_budget:           discrete   [100, 150, 200, 250, 300]

water_stress_threshold:    continuous [0.20, 0.90]
irrigation_dose:           discrete   [5, 10, 15, 20, 25, 30, 40]
irrigation_min_interval:   integer    [3, 14]
irrigation_season_budget:  discrete   [60, 90, 120, 150, 180, 240]
```

`start_dap / stop_dap` 第一版可以先固定为合理生育期窗口，减少搜索维度；第二版再纳入优化。

---

# 5. 多目标优化设计

## 5.1 第一版三个目标

对每个站点独立运行同一套优化框架：

```text
Objective 1: maximize grain_yield
Objective 2: minimize total_nitrogen
Objective 3: minimize total_irrigation
```

不要一开始把所有指标塞进单一 reward。

优先直接保留 Pareto front。

---

## 5.2 约束

建议使用 yield constraint，避免算法通过极端减水减氮得到“漂亮但不能生产”的方案。

优先定义：

```text
grain_yield >= 0.97 * expert_yield
```

同时保留：

```text
0.95 * expert_yield
0.98 * expert_yield
1.00 * expert_yield
```

用于敏感性分析。

如果某站点没有可靠 `expert_yield`，使用当前正式 benchmark 中最可靠的 reference scenario，并在结果中明确记录。

---

## 5.3 Pareto 解选择

正式结果不要只报告“最高产量点”。

至少自动提取：

```text
max_yield_solution
min_n_solution_under_yield_constraint
min_irrigation_solution_under_yield_constraint
knee_solution
balanced_solution
```

`balanced_solution` 使用归一化后离理想点最近的 Pareto solution。

所有选择规则必须预先写死，不允许根据结果人工挑最好看的点。

---

# 6. 训练/优化年份与独立验证年份

必须先审计每个站点现有天气年份。

要求：

1. 如果一个站点有足够多历史年份：
   - optimization years 用于搜索；
   - held-out years 用于独立验证。
2. 如果年份较少：
   - 使用 leave-one-year-out 或 deterministic split。
3. 不允许在 validation year 上再次调参数。
4. 必须把每个站点的年份分配保存为：

```text
configs/year_split.csv
```

字段：

```text
site
year
split
reason
```

---

# 7. 算法

优先使用：

```text
NSGA-III
```

推荐 Python 实现优先检查：

```text
pymoo
```

如果仓库环境无法安全增加依赖：

1. 先检查已有包；
2. 再决定是否新增；
3. 新增依赖必须记录；
4. 不允许破坏现有 gym-DSSAT 环境。

建议 smoke test：

```text
population_size: 48-96
generations: 20-40
optimizer_seeds: 3
```

正式实验再根据 DSSAT 单次运行成本扩大。

不要一开始就上几百代。

---

# 8. 两阶段运行策略

## Phase A：最小烟测

只选两个站点：

```text
1. SY：当前 PPO 已经有较好结果的站点
2. 一个当前最难站点：从 HL / YC / FQ 中根据已有 benchmark 自动选择
```

目的：

- 检验 controller 真正发送管理 action；
- 检验 NSGA-III 能形成正常 Pareto front；
- 检验搜索是否能找到接近或超过 expert 的方案；
- 检验计算成本。

必须记录每个 candidate 的：

```text
site
optimizer_seed
candidate_id
controller_parameters
yield
total_n
total_irrigation
n_events
irrigation_events
dssat_status
```

---

## Phase B：五站点正式运行

只有 Phase A 通过后才跑：

```text
SY
LC
HL
YC
FQ
```

五站点：

- controller 结构相同；
- objectives 相同；
- Pareto 解选择规则相同；
- optimizer 配置相同；
- 只允许 site-specific optimized parameters 不同。

---

# 9. 基线比较

正式结果至少与以下基线对比：

```text
null
expert
recorded_farmer
dssat_auto
best_existing_PPO
```

如果某站点某基线不可用，明确标记 `NA`，不要偷偷换成别的基线。

输出统一表：

```text
results/five_site_benchmark.csv
```

至少包含：

```text
site
year
scenario
yield
total_n
total_irrigation
nue
n_events
irrigation_events
optimizer_seed
policy_id
```

---

# 10. 成功判据

第一阶段不要要求“每个站点都同时最高产、最省水、最省氮”。

优先判定：

## Primary

五个站点都至少存在一个由统一框架自动得到的 Pareto solution，满足：

```text
yield >= 0.97 * expert_yield
```

且相对于 expert：

```text
total_n reduced
or
total_irrigation reduced
or
both reduced
```

## Strong success

如果能达到：

```text
yield >= expert_yield
```

同时：

```text
total_n < expert_total_n
and/or
total_irrigation < expert_total_irrigation
```

则标记为 strong success。

## Excellent success

若 balanced/knee solution 在多数 validation years 中对 expert 形成 Pareto dominance，则标记 excellent。

---

# 11. 必须做的诊断图

至少自动生成：

```text
1. five_site_pareto_front.png
2. five_site_yield_comparison.png
3. five_site_n_comparison.png
4. five_site_irrigation_comparison.png
5. five_site_resource_yield_tradeoff.png
6. controller_parameter_heatmap.png
7. daily_management_example_SY.png
8. daily_management_example_hard_site.png
```

每张图都同时保存：

```text
PNG
SVG
```

并保存对应 CSV。

---

# 12. 可解释性分析

第一版不要做复杂 SHAP。

先分析五站点自动找到的 controller parameters：

```text
n_stress_threshold
n_dose
n_min_interval_days
n_season_budget
water_stress_threshold
irrigation_dose
irrigation_min_interval_days
irrigation_season_budget
```

回答：

1. 湿润站点和干旱站点的水分阈值有何差异？
2. 高氮胁迫站点是否得到更积极的 N controller？
3. 最优总预算是否与 expert/farmer 明显不同？
4. 哪些参数在五站点最稳定？
5. 哪些参数高度 site-specific？

这部分未来直接服务论文 Discussion。

---

# 13. 第二阶段升级：surrogate-assisted optimization

只有满足以下任一条件才进入：

```text
A. DSSAT 单次计算导致 NSGA-III 正式运行成本过高；
B. 导师明确要求更强 AI/ML 属性；
C. 第一版结果稳定，希望增强论文方法创新性。
```

候选 surrogate：

```text
XGBoost
LightGBM
RandomForest
MLP
RBF
```

优先从：

```text
XGBoost / RBF
```

开始。

surrogate 输入：

```text
site encoding
weather summary
soil summary
controller parameters
```

输出：

```text
yield
total_n
total_irrigation
optional NUE
```

必须使用 DSSAT 独立验证 Pareto solutions。

surrogate 不能替代最终 DSSAT 验证。

---

# 14. 禁止事项

1. 不允许只挑最好的 optimizer seed。
2. 不允许只保留成功年份。
3. 不允许在 held-out validation years 上重新调参数。
4. 不允许覆盖旧实验。
5. 不允许手工为每个站点设计不同 controller 逻辑。
6. 不允许为了结果漂亮偷偷改变 expert baseline。
7. 不允许只保存图不保存原始 CSV。
8. 不允许大规模运行前不做 smoke test。
9. 不允许把 debug 结果写入 formal result。
10. 不允许删除失败运行，失败也要记录 status/reason。

---

# 15. 实验记录要求

在 `docs/` 中创建 Markdown 实验记录，例如：

```text
docs/2026-09-07_five_site_adaptive_moo_design.md
docs/2026-09-07_five_site_adaptive_moo_run_log.md
docs/2026-09-07_five_site_adaptive_moo_results.md
```

同时为本任务生成 PPT 形式的阶段记录：

```text
docs/2026-09-07_five_site_adaptive_moo_record.pptx
```

PPT 至少包括：

```text
1. Problem
2. Why pure cross-site RL is no longer the only route
3. Proposed DSSAT + state-feedback + NSGA-III framework
4. Decision variables
5. Multi-objective formulation
6. Five-site validation design
7. Baselines
8. Smoke-test results
9. Formal five-site results
10. Next step
```

PPT 中不得伪造未完成结果；未完成页面明确标 `Pending`。

---

# 16. GitHub 备份

执行前：

```bash
git status
git branch --show-current
git remote -v
```

优先新建分支：

```text
exp/047_five_site_adaptive_moo
```

在重要阶段提交：

```text
audit completed
smoke test completed
five-site formal run completed
figures and docs completed
```

如果 remote 和权限正常，push 到 GitHub。

如果无法 push：

- 不要伪装成功；
- 在 `docs/2026-09-07_five_site_adaptive_moo_run_log.md` 中记录原因；
- 保留本地 commit hash。

禁止 force push。

---

# 17. 本次 Codex 的执行顺序

严格按以下顺序：

1. 审计现有项目与五站点数据。
2. 输出 audit 文档和 `parameter_space_audit.csv`。
3. 实现统一 state-feedback controller。
4. 写 controller 单元测试。
5. 实现单站点 objective wrapper。
6. 接入 NSGA-III。
7. SY 单站点最小 smoke test。
8. 选择 HL/YC/FQ 中当前最难站点进行第二个 smoke test。
9. 检查 Pareto front 和 management events。
10. 若 smoke test 正常，再运行五站点。
11. 自动生成 benchmark CSV、Pareto CSV、图。
12. 生成 Markdown + PPT 实验记录。
13. Git commit；条件允许则 push。
14. 最终汇报：
    - 修改了哪些文件；
    - 新增了哪些文件；
    - 两站点 smoke test 是否成功；
    - 五站点是否完成；
    - 每站点最佳 balanced solution；
    - 相对 expert 的 yield/N/irrigation 变化；
    - 是否值得进入 surrogate-assisted Phase 2；
    - 所有 commit hash。

---

# 18. 最重要的研究原则

本实验的研究问题是：

> **能否通过一个统一的 DSSAT 驱动智能多目标优化框架，在不同农业生态站点自动生成 site-specific、可解释且具有竞争力的水氮管理策略？**

不要再把主要任务定义为：

> “如何把 PPO 调到五站点全部成功”。

第一版目标是先证明统一优化框架成立。

如果成功，再决定是否加入 surrogate model 提升计算效率与 AI 属性。
