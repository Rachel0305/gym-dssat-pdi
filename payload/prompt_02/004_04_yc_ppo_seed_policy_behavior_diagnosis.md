# 004_04：YC PPO seed variability 与策略行为诊断（不重新训练）

## 一、任务定位

上一阶段 `004_03` 已完成 YC random-weather PPO controlled pilot。

正式结果：

```text
historical-weather PPO:
ppo_seed = 0,1,2

random-weather WGEN PPO:
ppo_seed = 0,1,2

held-out WGEN evaluation:
weather_seed = 1081–1100

observed comparison:
2014–2023

pilot_decision = MIXED_SIGNAL
```

关键结果：

```text
held-out WGEN pooled reward:
historical = 0.830541
random-weather = 0.907329
relative difference = +9.2456%

held-out WGEN pooled yield:
+0.2990%

held-out WGEN pooled fertilizer:
-1.1111%

held-out WGEN pooled irrigation:
-55.47%

held-out WGEN P10 reward:
+34.2882%
```

但不同 PPO seed 的方向明显不一致：

```text
seed 0:
random-weather vs historical reward = +66.65%

seed 1:
-3.93%

seed 2:
-13.15%
```

Observed 2014–2023：

```text
seed 0: worse
seed 1: better
seed 2: worse
```

因此当前最重要的问题不是继续扩大训练，而是回答：

> **不同 PPO seed 为什么学出了差异如此大的管理策略？**

以及：

> **随机天气增强究竟改变了 PPO 的什么行为？**

---

# 二、本轮禁止重新训练

本轮必须是：

```text
DIAGNOSTIC ONLY
```

禁止：

```text
PPO retraining
fine-tuning
hyperparameter tuning
reward modification
new PPO seeds
weather regeneration for training
model selection
best-seed selection
checkpoint replacement
runtime modification
DSSAT rebuild
CNYC.CLI modification
WGEN refit
PPT/PPTX
```

必须复用 `004_03` 已训练完成的 6 个 verified models。

---

# 三、六个诊断对象

模型定义：

```text
H0 = Historical-weather PPO, ppo_seed 0
H1 = Historical-weather PPO, ppo_seed 1
H2 = Historical-weather PPO, ppo_seed 2

W0 = Random-weather PPO, ppo_seed 0
W1 = Random-weather PPO, ppo_seed 1
W2 = Random-weather PPO, ppo_seed 2
```

必须从：

```text
results/yc_random_weather_ppo/004_03/training_verified/
```

或 `004_03` 报告中记录的 verified model path 读取。

禁止使用首轮 `WTHER=M` 的无效模型。

---

# 四、核心诊断问题

本轮必须直接回答：

```text
Q1. 六个模型分别学成了什么管理策略？

Q2. PPO seed 0/1/2 的差异主要来自：
    irrigation？
    fertilizer？
    timing？
    action frequency？
    stress-response？
    weather-response？
    还是多项共同作用？

Q3. Random-weather training 相比 historical training，
    对同一 PPO seed 的行为到底改变在哪里？

Q4. H1 与 W0 是否实际上学成了高度相似甚至近似相同的 deterministic policy？

Q5. W0 为什么在 held-out WGEN 上表现极强，
    但在 observed 2014–2023 上明显变差？

Q6. 当前结果更符合哪一种解释：
    A. random-weather training 提高了找到某类好策略的概率；
    B. W0 只是偶然落入一个特殊策略吸引域；
    C. random-weather training 系统性改变了策略，但不同 PPO seed 对变化方向反应不同；
    D. 目前仍无法区分。
```

不能预设答案。

---

# 五、复用完全相同的 evaluation sets

重新运行 **evaluation only**，不训练。

必须使用与 `004_03` 相同的：

## A. Held-out WGEN

```text
weather_seed = 1081–1100
```

20 个 realization。

## B. Observed weather

```text
2014–2023
```

10 个年份。

所有模型：

```text
deterministic policy action
same evaluation environment
same initial management conditions
same reward
same action mask rules
same DSSAT config
```

如果已有逐步 evaluation logs 足够完整，可优先复用；
只有缺失必要字段时才重新进行 evaluation rollout。

---

# 六、逐 decision-step 记录

为每个：

```text
model × evaluation episode × timestep
```

保存至少：

```text
training_regime
ppo_seed
model_id

evaluation_weather_type
evaluation_weather_seed
evaluation_weather_year

date
doy
dap
istage

swfac
nstres
topwt
grnwt
xlai
totir
cumsumfert

RAIN
SRAD
TMAX
TMIN

action_index
irrigation_action_mm
fertilizer_action_kgN_ha

action_mask
valid_action_count

instant_reward
cumulative_reward

episode_total_irrigation
episode_total_fertilizer
```

如果 canonical state 中有其他正式变量，也可以保留。

不要新增新的状态定义。

输出：

```text
results/yc_random_weather_ppo/004_04/trajectories/evaluation_step_level.csv
```

如果文件过大，可按模型/天气拆分 CSV，并生成 manifest。

---

# 七、Action occupancy

对六个模型分别统计：

```text
16-action occupancy
```

因为当前动作网格：

```text
irrigation = [0,15,30,45] mm
N = [0,40,80,120] kg/ha
```

至少输出：

```text
action_index
irrigation
fertilizer
count
fraction
```

分别统计：

```text
all evaluation episodes
held-out WGEN only
observed 2014–2023 only
```

以及边际 occupancy：

```text
irrigation dose occupancy
fertilizer dose occupancy
```

重点回答：

```text
W0 的资源节省来自更多 no-op？
更低单次剂量？
更少 action events？
还是 timing 改变？
```

---

# 八、管理次数与剂量

每个 episode 统计：

```text
irrigation_event_count
fertilizer_event_count

total_irrigation
total_fertilizer

mean_irrigation_per_event
mean_fertilizer_per_event

first_irrigation_dap
last_irrigation_dap

first_fertilizer_dap
last_fertilizer_dap
```

同时列出：

```text
DAP distribution of actions
```

不要只比较最终累计总量。

---

# 九、管理时间轨迹

对每个模型生成：

```text
cumulative irrigation vs DAP
cumulative fertilizer vs DAP
```

至少提供：

```text
median
P25
P75
```

跨 evaluation episodes 汇总。

分别画：

```text
held-out WGEN
observed 2014–2023
```

重点检查：

```text
H0 vs W0
H1 vs W1
H2 vs W2
```

---

# 十、stress-response 行为

根据 canonical state：

```text
SWFAC
NSTRES
```

分析动作是否与 stress 状态相关。

不要擅自改变已有变量含义。

至少分箱：

```text
SWFAC <= 0.05
0.05 < SWFAC <= 0.25
0.25 < SWFAC <= 0.50
SWFAC > 0.50
```

若 canonical 语义表明 SWFAC 的方向与这里不适合，
必须按仓库已有定义修正，并记录原因。

NSTRES 同理使用合理分箱。

对每个 bin 统计：

```text
P(irrigation > 0)
mean irrigation dose

P(fertilizer > 0)
mean fertilizer dose
```

主要回答：

> Random-weather models 是否更依赖实时 stress cue，而不是固定 DAP 施策？

---

# 十一、weather-response 行为

分析决策与近期天气的关系。

不得加入 PPO 未观察到的未来天气信息。

可以用于事后诊断的历史窗口：

```text
RAIN previous 3 days
RAIN previous 7 days

mean TMAX previous 3 days
mean SRAD previous 3 days
```

这些只是 **post-hoc explanatory variables**，
不是 PPO observation。

明确标记：

```text
POST_HOC_DIAGNOSTIC_ONLY
```

比较：

```text
P(irrigation > 0 | recent rainfall bin)
P(fertilizer > 0 | recent rainfall bin)
```

以及动作与：

```text
SWFAC
NSTRES
recent rain
DAP
```

之间的关系。

不需要建立复杂预测模型；
优先使用透明的分箱统计和图。

---

# 十二、同 seed 配对行为差异

重点比较：

```text
H0 vs W0
H1 vs W1
H2 vs W2
```

在完全相同 evaluation weather 上计算：

```text
action agreement rate
irrigation-action agreement
fertilizer-action agreement

mean absolute irrigation dose difference
mean absolute fertilizer dose difference

difference in first action timing
difference in seasonal totals
```

注意：

由于两个 policy 采取不同动作后会导致 DSSAT state trajectory 分叉，

```text
不能把后续不同 state 上的 action disagreement
简单解释成“同一状态下 policy 不同”
```

必须明确区分：

```text
trajectory-level behavioral divergence
vs
same-state policy divergence
```

---

# 十三、专门检验 H1 与 W0

`004_03` 中：

```text
H1 held-out WGEN:
mean reward = 0.977
P10 = 0.759
minimum = 0.633

W0 held-out WGEN:
mean reward = 0.977
P10 = 0.759
minimum = 0.633
```

并且 observed comparison 中也出现相同：

```text
mean yield = 5348.288
N = 40
I = 45
```

不能仅凭 aggregate metrics 宣称：

```text
same policy
```

本轮必须验证。

比较：

```text
action occupancy
episode action sequences
resource trajectories
action timing
state-conditioned actions
same-state probe response
```

最终分类：

```text
IDENTICAL_POLICY_BEHAVIOR
NEAR_IDENTICAL_BEHAVIOR
SIMILAR_AGGREGATES_DIFFERENT_POLICY
NOT_SIMILAR
```

---

# 十四、Same-state policy probe

这是本轮非常重要的诊断。

因为普通 rollout 中不同 policy 会改变环境状态，
所以需要一个不推进 DSSAT 的 **policy-only probe**。

## Probe state 构建

从 evaluation trajectories 中预先、确定性抽取一组 state + action-mask：

建议：

```text
300–1000 probe states
```

来源分层：

```text
held-out WGEN
observed weather

early / mid / late season

low / medium / high SWFAC
low / medium / high NSTRES

different cumulative N/I conditions
```

不要只从某一个模型取状态。

建议从六个模型 trajectory 的 union 中固定抽样，
使用固定 probe sampling seed。

保存：

```text
policy_probe_states.csv
```

---

# 十五、在同一 probe state 上比较六个 policy

不 step environment。

对每个：

```text
probe_state
saved action_mask
```

让六个 policy 分别计算：

```text
deterministic action
masked action probability distribution
```

如 MaskablePPO API 可稳定获取 masked distribution。

若无法可靠提取 probability distribution：

至少比较：

```text
deterministic action
```

不要为了拿 logits 修改 SB3/runtime。

---

# 十六、Same-state similarity metrics

两两比较六个 policy：

```text
deterministic action agreement %
irrigation component agreement %
fertilizer component agreement %
```

若 probability distributions 可得：

计算：

```text
mean Jensen-Shannon divergence
```

或其他对称、稳定的分布距离。

不要使用未经说明的自定义“similarity score”。

输出 6×6 矩阵。

重点：

```text
H1 vs W0
H0 vs W0
H1 vs W1
H2 vs W2
```

---

# 十七、Policy archetype

基于真实行为描述六个模型。

允许归纳例如：

```text
low-input strategy
high-N strategy
high-irrigation strategy
conservative no-op strategy
early-input strategy
stress-responsive strategy
```

但这些名称必须由实际统计支持。

不要仅凭最终 N/I 总量给标签。

如果模型之间确实存在明显 clustering，
可以描述：

```text
behavioral archetypes
```

不要使用复杂无监督算法作为主要证据。

---

# 十八、重点解释 W0

必须单独建立：

```text
W0 diagnostic profile
```

因为它造成了 random-weather pooled improvement 的主要积极信号。

比较 W0：

```text
vs H0
vs H1
vs W1
vs W2
```

回答：

```text
为什么 W0 在 held-out WGEN reward 高？
是产量？
低 N？
低 I？
stress penalty 更少？
某种 timing pattern？
```

必须使用 reward decomposition。

然后检查：

```text
为什么 W0 observed 2014–2023 performance 明显下降？
```

逐年识别：

```text
哪些 observed years 下降最大
这些年份的天气特点
W0 在这些年份采取了什么动作
与 H0 的行为从哪里开始分叉
```

---

# 十九、逐年 / 逐天气 seed case study

不要只看平均。

自动选择：

```text
2 个 W0 相对 H0 改善最大的 held-out WGEN seeds
2 个 W0 相对 H0 下降最大的 held-out WGEN seeds

2 个 W0 相对 H0 下降最大的 observed years
```

选择规则必须按绝对 reward difference 排序，
不是人工挑选。

对这些 case 输出：

```text
daily weather
SWFAC/NSTRES
actions
cumulative N
cumulative I
reward trajectory
yield
final return
```

用来理解行为机制。

---

# 二十、Reward decomposition

沿用 canonical stress-aware reward。

不得使用旧 reward：

```text
0.06 * final_grnwt - 0.04 * cumfert
```

该旧公式仍为：

```text
SUPERSEDED / NOT_APPLICABLE
```

对每个 episode 尽可能拆出 canonical reward components：

```text
yield contribution
water cost
N cost
water stress relief / penalty contribution
N stress contribution
SWFAC process penalty
other canonical components
```

如果 wrapper 不能完整输出所有 component：

只报告能从 canonical implementation 精确重建的部分，
不能猜。

---

# 二十一、诊断判定框架

最后不要输出“哪个 seed 最好”。

应该回答以下结构：

## Finding A：random weather 是否改变 policy？

```text
YES / NO / MIXED
```

依据：

```text
same-seed action divergence
same-state probe divergence
resource trajectories
```

## Finding B：seed variability 的主要行为来源

从以下项目选出有证据的：

```text
irrigation intensity
fertilizer intensity
management timing
no-op frequency
stress response
weather response
policy archetype switching
```

可以多选。

## Finding C：H1 vs W0

```text
IDENTICAL_POLICY_BEHAVIOR
NEAR_IDENTICAL_BEHAVIOR
SIMILAR_AGGREGATES_DIFFERENT_POLICY
NOT_SIMILAR
```

## Finding D：W0 held-out gain 是否能解释

```text
YES
PARTIALLY
NO
```

并给出具体机制。

## Finding E：下一步是否值得扩大 PPO seeds

```text
YES
YES_WITH_PREDEFINED_DIAGNOSTIC_HYPOTHESIS
NO
```

---

# 二十二、关于“天气增强有没有用”的最终回答

报告必须单独有一节：

```text
What does this diagnosis imply about weather augmentation?
```

只能根据本轮证据选择类似：

```text
1. Weather augmentation consistently changes policy behavior,
   but improvement remains seed-dependent.

2. Weather augmentation appears to increase the probability of reaching
   a favorable policy archetype, but more PPO seeds are required
   to estimate that probability.

3. The apparent gain is driven by one anomalous PPO seed and
   no systematic behavioral mechanism is supported.

4. Evidence remains insufficient.
```

不要提前指定哪一个。

---

# 二十三、不要做的推断

禁止：

```text
seed 0 is the best model
therefore choose seed 0

random weather works because pooled reward is higher

PPO is unstable therefore algorithm must be modified

observed 2014–2023 proves generalization failure
```

当前只是诊断。

---

# 二十四、结果目录

使用：

```text
results/yc_random_weather_ppo/004_04/
```

建议：

```text
config/
trajectories/
action_occupancy/
resource_trajectories/
stress_response/
weather_response/
policy_similarity/
case_studies/
reward_decomposition/
figures/

diagnostic_summary.json
experiment_log.md
```

---

# 二十五、至少输出的机器可读结果

```text
model_manifest.csv

evaluation_episode_summary.csv
evaluation_step_level_manifest.csv

action_occupancy_by_model.csv
management_event_summary.csv
management_timing_summary.csv

stress_response_summary.csv
weather_response_summary.csv

same_seed_pair_behavior_comparison.csv

policy_probe_states.csv
policy_probe_actions.csv
policy_similarity_matrix.csv

H1_W0_similarity_summary.json
W0_diagnostic_profile.json

case_study_manifest.csv
reward_component_summary.csv

diagnostic_decision.json
```

---

# 二十六、图表

至少：

```text
1. 16-action occupancy heatmap / equivalent clear plot
2. cumulative irrigation vs DAP
3. cumulative fertilizer vs DAP
4. irrigation probability vs SWFAC
5. fertilizer probability vs NSTRES
6. same-state action-agreement matrix
7. paired H0/W0, H1/W1, H2/W2 behavior differences
8. W0 vs H0 selected case trajectories
```

如果 heatmap 实现会引入额外复杂依赖，
可以使用普通 matplotlib matrix image。

不要安装新 plotting package。

---

# 二十七、中文报告

生成：

```text
docs/yc_ppo_seed_variability_and_policy_behavior_diagnosis.md
```

结构至少：

```text
1. Why diagnosis before more training
2. Existing pilot result
3. Six models
4. Evaluation replay design
5. Action occupancy
6. Resource use
7. Management timing
8. Stress response
9. Weather response
10. Same-seed paired behavior
11. Same-state policy probe
12. H1 vs W0
13. W0 mechanism
14. Held-out vs observed case studies
15. Reward decomposition
16. Policy archetypes
17. What weather augmentation changed
18. What this means for the hypothesis
19. Recommended next experiment
20. Limitations
21. Files / tests / git
```

---

# 二十八、测试与 QC

至少：

```text
verified model paths only
no invalid WTHER=M models used

evaluation sets identical across models

held-out seeds = 1081–1100
observed years = 2014–2023

deterministic evaluation

no training call executed

step-level action totals reconcile with episode totals

reward decomposition reconciles with episode return
when exact reconstruction is possible

probe states fixed before pairwise comparison

same saved action mask used for all models on each probe

no seed/model excluded
```

---

# 二十九、运行环境

允许新增：

```text
repo-level diagnostic scripts
analysis scripts
CSV/JSON/PNG/MD outputs
```

禁止：

```text
pip install
apt install
runtime rebuild
SB3 patch
DSSAT patch
```

如果 policy probability extraction 需要修改 installed package：

```text
SKIP probability divergence
retain deterministic same-state action comparison
```

不要为诊断改环境。

---

# 三十、Git

本地提交：

```text
analysis: diagnose YC PPO seed policy behavior
```

只 stage 本任务相关文件。

工作区无关修改保持原样。

未经用户明确批准：

```text
git push = NO
```

---

# 三十一、最终终端摘要

必须输出：

```text
=== YC PPO SEED / POLICY BEHAVIOR DIAGNOSIS SUMMARY ===

models_analyzed:
H0,H1,H2,W0,W1,W2

training_run_performed:
NO

heldout_wgen_eval:
1081-1100

observed_eval:
2014-2023

evaluation_replay_status:

action_occupancy_status:
management_timing_status:
stress_response_status:
weather_response_status:

random_weather_changes_policy_behavior:
YES / NO / MIXED

H0_vs_W0_action_agreement:
H1_vs_W1_action_agreement:
H2_vs_W2_action_agreement:

H1_vs_W0_same_state_action_agreement:
H1_vs_W0_policy_similarity_class:

main_source_of_seed_variability:
[one or more supported mechanisms]

W0_heldout_gain_explained:
YES / PARTIALLY / NO

W0_heldout_gain_main_mechanism:

W0_observed_drop_explained:
YES / PARTIALLY / NO

W0_observed_drop_main_mechanism:

policy_archetypes_found:
YES / NO
policy_archetype_summary:

weather_augmentation_interpretation:

recommended_next_step:

larger_ppo_seed_experiment_recommended:
YES / YES_WITH_PREDEFINED_DIAGNOSTIC_HYPOTHESIS / NO

PPO_retrained:
NO
PPO_algorithm_modified:
NO
reward_modified:
NO
runtime_modified:
NO
CNYC_CLI_modified:
NO
seed_cherry_picking:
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
