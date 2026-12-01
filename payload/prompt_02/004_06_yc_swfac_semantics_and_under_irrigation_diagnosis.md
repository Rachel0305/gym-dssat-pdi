# 004_06：YC seed 3 的 SWFAC 语义核对与 2014/2019 低产机制审计

## 一、任务背景

004_05 多 seed 实验已经完成。随后对 reward-selected `seed 3` 做五情景/逐年对比时发现：

```text
2014:
PPO seed 3 yield ≈ 4203 kg/ha
irrigation ≈ 75 mm
N ≈ 120 kg/ha

2019:
PPO seed 3 yield ≈ 4101 kg/ha
irrigation ≈ 75 mm
N ≈ 80 kg/ha
```

同年份其他策略/seed 可以达到明显更高产量，例如：

```text
2014:
PPO seed 4 ≈ 9403 kg/ha
Expert ≈ 9518 kg/ha

2019:
PPO seed 4 ≈ 7607 kg/ha
Expert ≈ 7454 kg/ha
```

已有分析提出：

> seed 3 在 2014、2019 的低产可能主要与灌溉不足和策略缺乏天气自适应有关。

但当前存在一个必须先解决的语义冲突：

此前部分报告写：

```text
SWFAC ≈ 0 → 近似无胁迫
数值越大 → 水分胁迫越强
```

而最近诊断又使用了：

```text
SWFAC < 0.5
```

作为水分胁迫线索。

这两种解释可能不是同一个变量口径。

因此本轮首要任务不是继续推断，而是：

> **追踪 SWFAC 从 DSSAT 原始变量到 Gym-DSSAT observation、wrapper 转换、reward penalty 和最终日志字段的完整数据链，明确每个字段的真实含义和方向。**

只有完成该核对后，才能重新判断 2014/2019 是否主要由 under-irrigation 导致。

---

## 二、本轮任务类型

```text
AUDIT + DIAGNOSTIC ONLY
```

禁止：

```text
PPO retraining
fine-tuning
hyperparameter tuning
reward modification
action-space modification
mask modification
new PPO seeds
weather augmentation changes
runtime rebuild
DSSAT patch
SB3 patch
CNYC.CLI modification
WGEN refit
PPT/PPTX
```

允许：

```text
代码静态追踪
读取已有日志 / CSV / JSON / DSSAT 输出
evaluation-only replay（仅在现有日志不足以确定变量口径时）
生成新的审计表、诊断图、Markdown 报告
```

如需要 evaluation replay：

- 只能加载已有 verified checkpoint；
- 不得训练；
- 必须保持原 year / weather / crop / reward / action / mask / runtime 不变；
- 只为捕获缺失诊断变量；
- 明确标记 `EVALUATION_ONLY_REPLAY`。

---

## 三、核心科学问题

本轮必须回答：

```text
Q1. 当前日志中的 SWFAC 到底是什么变量？

Q2. DSSAT raw SWFAC 的物理意义和数值方向是什么？

Q3. Gym-DSSAT 是否直接暴露 raw SWFAC，还是做了转换？

Q4. 项目 wrapper / post-processing 是否使用：
    raw SWFAC
    1 - SWFAC
    stress = f(SWFAC)
    或其他转换？

Q5. reward 中 SWFAC threshold=0.05 / coef=50
    实际作用于哪个变量？
    公式到底是什么？

Q6. 004_04 / 004_05 报告中的：
    mean_SWFAC
    SWFAC guardrail penalty
    stress-response bin
    是否使用了同一个口径？

Q7. 在统一正确语义后，
    2014 和 2019 的 seed 3 是否确实表现出显著水分胁迫？

Q8. seed 3 的低产是否主要由：
    A. irrigation total 太低
    B. irrigation timing 不合理
    C. 缺乏天气响应
    D. N 不足
    E. 初始土壤水分 / phenology / 其他原因
    造成？

Q9. “seed 3 在 2014/2019 under-irrigation”这一机制假设：
    SUPPORTED / PARTIALLY_SUPPORTED / NOT_SUPPORTED / INSUFFICIENT
```

不能预设答案。

---

## 四、先做变量 provenance trace

这是本轮最重要的一步。

必须从源码追踪：

```text
DSSAT output/internal variable
    ↓
gym-dssat-pdi state / observation
    ↓
项目 wrapper
    ↓
reward implementation
    ↓
evaluation trace
    ↓
CSV / JSON / report field
```

重点字段：

```text
SWFAC
swfac
water_stress
water_stress_relief
swfac_penalty
SWFAC_guardrail
```

以及项目中任何同义/派生字段。

---

## 五、必须找到并记录的代码位置

至少定位：

```text
1. DSSAT / PDI 中 SWFAC 来源
2. gym-dssat-pdi 暴露 SWFAC 的位置
3. observation schema 中 SWFAC 的写入位置
4. reward wrapper 中使用 SWFAC 的位置
5. threshold=0.05 / coef=50 的实际代码
6. evaluation logger 中保存 SWFAC 的位置
7. 004_04 / 004_05 分箱分析中读取 SWFAC 的位置
```

输出表：

```text
results/yc_random_weather_ppo/004_06/swfac_variable_provenance.csv
```

字段至少：

```text
stage
file
function_or_class
source_variable
output_variable
transformation
range
higher_means_more_stress
used_in_reward
used_in_report
evidence
```

---

## 六、禁止凭常识自动纠正

即使 DSSAT 文档通常对 SWFAC 有经典定义，也不能直接用一般知识覆盖仓库实际实现。

必须同时给出：

```text
A. DSSAT raw variable semantics
B. 当前仓库 effective runtime semantics
```

如果二者不同，明确写：

```text
RAW_DSSAT_SWFAC != PROJECT_LOGGED_SWFAC
```

如果一致，也要有源码证据。

---

## 七、明确 reward 的完整 SWFAC 公式

必须输出完整公式，而不是只写：

```text
threshold = 0.05
coef = 50
```

要明确：

```text
penalty_input = ?
threshold_condition = ?
penalty_formula = ?
sign = ?
scale = ?
per-step or terminal?
```

不要自行猜公式。

输出：

```text
results/yc_random_weather_ppo/004_06/swfac_reward_formula_audit.json
```

---

## 八、重新审计 004_04 / 004_05 的 SWFAC 表述

检查此前报告中所有与 SWFAC 方向相关的描述：

```text
0 near no stress
higher = more stress
SWFAC < 0.5 means stress
SWFAC > 0.05 bins
guardrail penalty
```

逐项判定：

```text
CORRECT
AMBIGUOUS
INCORRECT
FIELD_MIXED
```

如果发现旧报告文字口径错误：

- 不覆盖旧报告；
- 新建 correction note；
- 明确指出错误只影响“解释文字”还是影响实际数值分析；
- 检查是否会改变 004_04 / 004_05 的主要结论。

输出：

```text
docs/yc_swfac_semantics_correction_note.md
```

---

## 九、2014 / 2019 seed 3 机制诊断

完成 SWFAC 语义核对后，再分析：

```text
selected model:
PPO seed 3
```

注意称呼：

```text
reward-selected seed 3
```

不要称：

```text
highest-yield seed
best agronomic seed
```

因为 seed 3 是按 canonical reward / 跨域表现选择的，不是按产量最大选择。

---

## 十、最少比较对象

针对 2014、2019：

至少比较：

```text
PPO seed 3
PPO seed 4
Official Expert
```

如果现有五情景正式结果已经可直接读取，再加入：

```text
Farmer
DSSAT auto
No-management / other frozen baseline
```

但不要为了凑五情景重新定义 baseline。

---

## 十一、逐年 season-level 指标

为 2014、2019 至少输出：

```text
yield
total irrigation
total fertilizer
reward
SWFAC guardrail penalty
mean / max / percentile water-stress variable
mean / max NSTRES
irrigation_event_count
fertilizer_event_count
first/last irrigation DAP
first/last fertilizer DAP
```

如果已有：

```text
ET
soil water
root-zone soil water
transpiration
biomass
LAI
phenology stage
```

也加入。

没有就标记：

```text
NOT_AVAILABLE
```

不能推断。

---

## 十二、逐日机制分析

对 2014、2019 的 seed 3 与对照，画逐日过程：

```text
RAIN
irrigation action
cumulative irrigation

correctly interpreted SWFAC / water-stress variable
NSTRES

如可用：
soil water
root-zone soil water
LAI
biomass
grain weight
```

重点标记：

```text
irrigation dates
fertilizer dates
first strong water-stress onset
major rainfall events
phenology stage boundaries（若可用）
```

---

## 十三、检查“固定早期灌溉”假设

已有观察：

```text
seed 3 在 2014 / 2019
主要在 DAP 0、8 左右灌溉
后续几乎不补水
```

请扩展到 observed 2014–2023 全部年份，检查 seed 3：

```text
每年 irrigation action dates
每年 irrigation dose
每年 total irrigation
每年 weather rainfall
每年 water-stress summary
每年 yield
```

计算：

```text
action-date agreement across years
irrigation-sequence uniqueness
number of distinct irrigation schedules
```

目的是回答：

> seed 3 是否面对不同 observed weather 仍几乎执行同一套固定灌溉方案？

如果是，称为：

```text
LOW_WEATHER_ADAPTIVITY
```

如果不是，不要这样表述。

---

## 十四、和 seed 4 比较“适应性”

同样提取 seed 4 在 2014–2023 的：

```text
irrigation timing
irrigation amount
fertilizer timing
fertilizer amount
yield
water stress
```

比较：

```text
seed 3 schedule variability
vs
seed 4 schedule variability
```

重点回答：

> seed 4 高产是否来自更高总水量，还是来自对年份天气变化更明显的 adaptive timing？

不能只看总量。

---

## 十五、天气背景

对 observed 2014–2023 计算统一天气指标：

```text
season rainfall
rain days
max dry spell
mean Tmax
days Tmax >= 35 C
mean SRAD
```

如果已有正式 season window，沿用正式 window。

不要用不同年份不同窗口。

标出：

```text
2014
2019
```

相对于十年分布的位置。

---

## 十六、检验“天气不能单独解释”

需要明确比较：

```text
same year
same weather
different policy
```

特别是：

```text
2014:
seed 3 vs seed 4 vs Expert

2019:
seed 3 vs seed 4 vs Expert
```

如果在相同天气下 seed 4 / Expert 明显高产，而 seed 3 低产，则可以支持：

> weather alone is insufficient to explain the yield collapse.

但不要因此自动断言全部差异都来自 irrigation。

---

## 十七、检验氮胁迫是否主导

统一正确解释 `NSTRES`。

至少输出：

```text
mean
max
P90
days_above_relevant_threshold（若仓库已有正式阈值）
```

如果 NSTRES 全程很低：

可以写：

> current trace does not support N stress as the primary driver.

不要写：

> N has no effect.

因为较低 N 投入仍可能通过未捕获机制影响产量。

---

## 十八、under-irrigation 判定框架

最后必须按证据判定：

### SUPPORTED

至少同时有：

```text
1. seed 3 irrigation 明显低于高产对照
2. 正确解释后的 water-stress 指标明显更差
3. stress 出现在关键生育阶段或产量损失之前
4. same-weather 高产对照不存在同等水分胁迫
5. N stress 证据明显弱于 water stress
```

### PARTIALLY_SUPPORTED

满足其中部分，但：

```text
缺 daily soil-water / phenology / biomass
或因果时序证据不完整
```

### NOT_SUPPORTED

正确变量语义下没有显著水分胁迫，或低产与水分指标不一致。

### INSUFFICIENT

关键 runtime 变量无法获取。

---

## 十九、不要直接修改 reward

本轮即使确认 under-irrigation，也只允许提出下一步实验建议。

禁止直接：

```text
降低 water cost coefficient
提高 yield coefficient
修改 SWFAC penalty
强制 minimum irrigation
增加 weather observation
```

这些必须作为后续独立单因素实验。

---

## 二十、图表样式

如果生成图：

> **必须先寻找项目里之前 YC 正式图对应的 plotting script / PNG，并尽量复用同样的颜色、字体、marker、线宽、legend、背景和 subplot 布局。不要重新设计新画风。**

优先参考项目中已有：

```text
figure4_100k_by_year_stability
旧 five-scenario daily figures
YC_PPO_training_domain_augmentation_report
```

如果旧脚本存在：

```text
直接复用 style settings
```

---

## 二十一、必须生成的图

至少：

```text
1. 2014 seed3 vs seed4 vs Expert daily water-stress / rainfall / irrigation
2. 2019 seed3 vs seed4 vs Expert daily water-stress / rainfall / irrigation
3. seed3 2014–2023 yearly yield + irrigation + rainfall overview
4. seed3 vs seed4 2014–2023 irrigation timing heatmap / timeline
5. yearly water-stress summary vs yield
```

如果 soil water / LAI / biomass 可用，再增加机制图。

---

## 二十二、输出目录

使用：

```text
results/yc_random_weather_ppo/004_06/
```

建议：

```text
source_trace/
yearly/
daily/
figures/
qc/
```

至少输出：

```text
swfac_variable_provenance.csv
swfac_reward_formula_audit.json
swfac_report_statement_audit.csv

seed3_seed4_yearly_management_2014_2023.csv
yca2014_mechanism_comparison.csv
yca2019_mechanism_comparison.csv

seed3_irrigation_schedule_by_year.csv
seed4_irrigation_schedule_by_year.csv

weather_context_2014_2023.csv
mechanism_decision.json
experiment_log.md
```

---

## 二十三、中文报告

生成：

```text
docs/yc_seed3_2014_2019_under_irrigation_diagnosis.md
```

结构至少：

```text
1. Why this audit was needed
2. SWFAC raw definition
3. Effective project/runtime SWFAC definition
4. Full SWFAC provenance chain
5. Reward guardrail formula
6. Correction of previous SWFAC wording
7. 2014 weather + management
8. 2019 weather + management
9. Seed 3 vs seed 4
10. Seed 3 weather adaptivity across 2014–2023
11. Water stress evidence
12. Nitrogen stress evidence
13. Yield-loss mechanism
14. Under-irrigation hypothesis decision
15. What remains unknown
16. Recommended next single-factor experiment
17. Files / QC / Git
```

---

## 二十四、QC

至少确认：

```text
no PPO training executed
verified checkpoint only

2014 / 2019 weather identical across compared policies
SWFAC raw/transformed fields not mixed
reward penalty formula traced to source code
old report statements audited

daily action totals reconcile with seasonal totals
yearly yield matches existing 004_05 / five-scenario outputs
seed 3 / seed 4 identities correct

no new seed selection
no cherry-picking
```

---

## 二十五、Git

本地 commit：

```text
analysis: audit YC SWFAC semantics and under-irrigation mechanism
```

只 stage 本任务相关文件。

未经用户明确批准：

```text
git push = NO
```

不清理原有工作区其他修改。

---

## 二十六、最终终端摘要

必须输出：

```text
=== YC SWFAC / UNDER-IRRIGATION DIAGNOSIS SUMMARY ===

training_performed:
NO

swfac_raw_semantics:

logged_swfac_semantics:

raw_and_logged_swfac_same_variable:
YES / NO

swfac_transformation:

higher_logged_value_means_more_water_stress:
YES / NO

swfac_guardrail_input_variable:

swfac_guardrail_formula:

previous_004_04_swfac_wording:
CORRECT / PARTLY_INCORRECT / INCORRECT / MIXED_FIELDS

previous_004_05_swfac_wording:
CORRECT / PARTLY_INCORRECT / INCORRECT / MIXED_FIELDS

does_semantics_correction_change_004_05_main_performance_conclusion:
YES / NO

seed3_2014_yield:
seed3_2014_irrigation:
seed3_2014_N:

seed3_2019_yield:
seed3_2019_irrigation:
seed3_2019_N:

seed3_weather_adaptivity:
HIGH / MODERATE / LOW / INSUFFICIENT

seed4_weather_adaptivity:
HIGH / MODERATE / LOW / INSUFFICIENT

2014_water_stress_evidence:
STRONG / MODERATE / WEAK / NONE / INSUFFICIENT

2019_water_stress_evidence:
STRONG / MODERATE / WEAK / NONE / INSUFFICIENT

nitrogen_stress_primary_driver:
SUPPORTED / NOT_SUPPORTED / INSUFFICIENT

weather_alone_explains_low_yield:
YES / NO / PARTLY / INSUFFICIENT

under_irrigation_hypothesis:
SUPPORTED / PARTIALLY_SUPPORTED / NOT_SUPPORTED / INSUFFICIENT

main_supported_mechanism:

remaining_uncertainties:

recommended_next_single_factor_experiment:

runtime_modified:
NO

reward_modified:
NO

PPO_modified:
NO

ppt_created:
NO

report_md:
results_directory:

tests_status:
git_commit:
git_push: NO
github_backup_status:
```
