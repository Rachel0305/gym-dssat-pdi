# Codex 任务：YC PPO V1 数据增强的完整指标回放 + 3-seed 配对复核

## 0. 本轮任务定位

当前 YC/YCA 的 V1 training-domain augmentation 已经得到明确正信号：

- Original PPO（055）在 25K 时表现较好，但 50K–100K 明显退化；
- Augmented PPO（221YCA）在 25K–100K 的 validation yield 基本稳定在约 8.14–8.20 t/ha；
- 100K seed 0 下，Augmented PPO 的 yield 约等于 expert，N 略低、PFP_N 略高、irrigation 略高；
- 当前仍缺 exact WP_ET / ETCP replay，且只有 1 个 formal seed。

因此本轮**不设计新的 G×E V2，不改 PPO，不改 reward，不改 action space，不改资源约束，不进入其他站点**。

本轮只回答两个问题：

> 1. V1 的完整资源效率指标（尤其 WP_ET）是什么？
> 2. “Augmented PPO 比 Original 更稳定、接近 expert”这一模式能否在 3 个 fixed seeds 下复现？

本轮结束后，再决定：
- YC 是否可以 provisional 封板；
- 或者是否需要有针对性的 V2 数据增强。

---

## 1. 冻结实验定义

### 1.1 Original PPO

冻结参考：

```text
055_00_yca_lowIC_expanded_action_maskableppo
```

保持其正式配置不变，包括：

```text
site = YC/YCA
input profile = lowIC
train years = 2004–2013
validation years = 2014–2023
observation = 046_02_raw_observation
MaskablePPO
MLP = [64,64]
learning rate = 0.0003
gamma = 1.0
GAE lambda = 1.0
n_steps = 144
batch_size = 144
n_epochs = 5
entropy coefficient = 0.01
clip = 0.2
training budget = 100K
checkpoints = 25K / 50K / 75K / 100K
16 joint actions:
I = [0,15,30,45] mm
N = [0,40,80,120] kg/ha
```

沿用现有 stress-aware reward、swfac guardrail、budget / interval / DAP safety wrapper。

禁止修改。

### 1.2 Augmented PPO V1

冻结：

```text
221YCA_yc_ppo_domain_augmentation
```

唯一相对 Original 的主动变化仍然是：

```text
training-domain diversity
```

即：

```text
10 个训练源年 × 6 个完整天气情景 = 60 个训练情景
```

使用现有已经通过物理门的固定 WTH scenario variants。

禁止新增：
- WGEN / LARS-WG；
- 新 rainfall scaling；
- Tmax/Tmin/radiation 独立扰动；
- IC 混合；
- genotype randomization；
- context-conditioning；
- reward / PPO / network / action / constraint 修改。

---

## 2. 第一阶段：补 exact WP_ET / ETCP replay

这是本轮第一优先级。

### 2.1 先审计项目中 baseline 的 WP_ET 计算来源

先定位当前 baseline 中：

```text
WP_ET
ETCP
Summary.OUT
PlantGro.OUT / SoilWat.OUT / ET outputs
```

的正式计算链。

要求：

1. 复用项目已有、已验证的 WP_ET 定义；
2. 不自行从 daily CSV 猜公式；
3. 不把新的 WUE 定义混进现有指标；
4. 不修改 baseline 的历史值；
5. 如果 exact replay 所需输出缺失，明确指出缺哪一个文件/字段，不要用近似替代。

### 2.2 回放范围

至少补：

```text
Original PPO seed 0:
25K / 50K / 75K / 100K

Augmented PPO seed 0:
25K / 50K / 75K / 100K
```

validation years：

```text
2014–2023
```

若技术成本很低，也同时输出逐年值。

### 2.3 结果字段

保存：

```text
method
seed
checkpoint
evaluation_year
yield
ETCP
WP_ET
total_irrigation
total_nitrogen
PFP_N
reward
```

输出：

```text
results/yc_v1_exact_efficiency_replay.csv
```

以及简要报告：

```text
docs/yc_v1_exact_efficiency_replay.md
```

---

## 3. Provisional stopping criteria（仅用于 YC 开发阶段）

以下是**当前工程阶段的 provisional reference criteria**，不是最终论文硬判据。

### 3.1 当前参考

以 official/extension expert 为参考。

当前先使用：

```text
3-seed mean Yield >= 98% of expert
每个 seed mean Yield >= 95% of expert

3-seed mean Irrigation <= 110% of expert
3-seed mean N <= 100% of expert
3-seed mean PFP_N >= 100% of expert

3-seed mean WP_ET >= 95% of expert
```

注意：

- 这是“是否可以停止调 YC、进入下一站点”的工程参考；
- 不是论文最终 success/fail 规则；
- 不要求 PPO Pareto-dominate expert；
- 允许有限 water–N trade-off；
- 但不能依赖明显增加总体资源投入维持高产。

### 3.2 criteria changelog

建立：

```text
docs/yc_provisional_criteria_changelog.md
```

初始记录当前这版 criteria。

以后如果需要修改 provisional criteria，必须记录：

```text
date
old criterion
new criterion
reason
evidence basis
whether change was made before or after a new formal run
```

本轮 Codex **不得修改这些 criteria**。

如果发现这些参考本身明显不适用，只在最终报告里提出修改建议，不自动改。

---

## 4. 第二阶段：3-seed 配对复核

只有 exact WP_ET replay 完成或确认 technically unavailable 后，进入本阶段。

### 4.1 fixed seeds

使用：

```text
seed = 0, 1, 2
```

其中：

- seed 0 已有正式 Original / Augmented 结果，优先复用；
- 如果 seed 0 的某些 exact replay 必须重跑，只重跑必要部分；
- seed 1、2 分别训练 Original 与 Augmented。

最终必须形成配对：

```text
Original seed 0
Augmented seed 0

Original seed 1
Augmented seed 1

Original seed 2
Augmented seed 2
```

### 4.2 必须保持配对一致

Original 与 Augmented 对同一个 seed 必须保持：

```text
相同 PPO config
相同 train/validation split
相同 100K training budget
相同 checkpoint schedule
相同 evaluation years
相同 baseline definitions
相同 safety constraints
```

唯一允许不同的仍然是：

```text
Original: 原 training-domain
Augmented: 60-scenario V1 training-domain
```

### 4.3 不允许 cherry-pick checkpoint

正式主结果仍然报告：

```text
100K checkpoint
```

同时保留：

```text
25K / 50K / 75K / 100K
```

作为 training stability 轨迹。

不要因为 50K 看起来好而把 50K 事后改成主结果。

---

## 5. 3-seed 输出指标

至少输出：

```text
Yield
Irrigation
N
PFP_N
WP_ET
Reward
```

如果项目已有并可无歧义得到其它正式指标，可附加，但不要改变核心比较框架。

逐 seed、逐 evaluation year、逐 checkpoint 保存。

建议输出：

```text
results/yc_v1_three_seed_summary.csv
results/yc_v1_three_seed_by_year.csv
results/yc_v1_three_seed_checkpoint_trajectory.csv
```

---

## 6. 必须生成的图

不要做过多图，优先 4 张：

### Figure 1 — checkpoint yield stability

```text
x = 25K / 50K / 75K / 100K
y = validation mean yield
lines = Original vs Augmented
error bars / ribbons = 3-seed variation（如果实现方便）
```

### Figure 2 — 100K multi-objective comparison

比较：

```text
Original
Augmented
Expert
Farmer
```

至少展示：

```text
Yield
Irrigation
N
PFP_N
WP_ET
```

### Figure 3 — seed robustness

展示 100K：

```text
seed 0 / 1 / 2
```

的：

```text
yield
irrigation
N
PFP_N
WP_ET
```

### Figure 4 — by-year stability

2014–2023 validation years：

```text
Original vs Augmented
```

重点看是否仍有少数年份性能崩塌。

---

## 7. provisional criteria 评价方式

完成 3-seed 后，按第 3 节当前 criteria 输出一张表：

```text
criterion
threshold
observed_value
pass/fail
```

### 7.1 允许三种结论

#### A. provisional_success

如果：

- Augmented 在 3 seeds 下明显优于 Original；
- checkpoint stability 改善可复现；
- 与 expert 形成有竞争力的 multi-objective trade-off；
- 当前 provisional criteria 基本满足；

输出：

```text
YC status = provisional_success
```

然后 STOP。

不要进入下一个站点。

#### B. partial_improvement

如果：

- Augmented 的改善可复现；
- 但某一个或少数资源指标稳定存在明显劣势；
- 或某些 provisional criteria 未满足；

输出：

```text
YC status = partial_improvement
```

同时指出下一轮 V2 应精确针对哪个维度，而不是泛泛继续增加 G×E 复杂度。

#### C. augmentation_not_robust

如果：

- seed 0 的改善不能在 seed 1/2 复现；
- 或 Augmented 仍出现明显 checkpoint collapse；

输出：

```text
YC status = augmentation_not_robust
```

不要继续 V2，不要自动调 PPO。

---

## 8. 本轮不做的事情

本轮明确禁止：

```text
新的 G×E V2
WGEN / LARS-WG
新的 weather perturbation
IC randomization
genotype randomization
context-conditioned PPO
reward 修改
network 修改
action space 修改
resource constraint 修改
新的算法
HLA / FQ / SY / LC
```

如果结果提示这些可能值得做，只能写到：

```text
Next-step recommendation
```

不能自动执行。

---

## 9. 实验记录与 Git

新建独立实验目录，例如：

```text
experiments/<new_id>_yc_ppo_v1_three_seed_confirmation/
```

不要覆盖：

```text
055_*
221YCA_*
```

保存：

```text
configs/
scripts/
results/
figures/
logs/
snapshots/
```

生成：

```text
docs/yc_v1_exact_efficiency_replay.md
docs/yc_provisional_criteria_changelog.md
docs/yc_v1_three_seed_confirmation.md
```

所有失败 seed / failed replay 都保留 status/reason。

完成后 Git commit。

不强制 push。

---

## 10. 最终报告格式

Codex 最终回复必须按以下结构：

```text
A. exact WP_ET / ETCP replay 是否完成
B. WP_ET 的正式定义与来源
C. Original vs Augmented seed 0 的完整指标
D. 3-seed formal run 是否全部完成
E. 3-seed mean ± variability
F. Original vs Augmented 的 checkpoint stability
G. 2014–2023 by-year stability
H. 与 expert / farmer 的 multi-objective comparison
I. provisional criteria 对照表
J. YC status:
   provisional_success / partial_improvement / augmentation_not_robust
K. 如果未 provisional success，最需要解决的唯一主要问题是什么
L. 所有关键文件路径
M. Git commit
N. 本轮未执行事项
```

---

## 11. 最后强调

本轮不是继续扩数据。

本轮的任务是：

> **把 YC V1 这个已经出现明显正信号的结果坐实。**

先补完整效率指标，再做 3-seed 配对复核。

只有当 3-seed 结果证明 V1 仍有一个真实、稳定、明确的缺口时，才进入下一轮有针对性的 V2 设计。

YC 没有形成清晰结论之前，不进入下一个站点。
