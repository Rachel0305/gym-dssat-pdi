# Codex任务：PPO方法与农业应用文献综述（10篇核心文献，阶段1）

## 0. 任务目的

当前项目使用 PPO / MaskablePPO 与作物模型环境进行灌溉 + 氮肥联合管理。已有实验显示：
- PPO 可以学到高产策略，但部分训练轨迹会出现 learned-then-lost / policy degradation；
- 已尝试 fixed KL guard 等局部稳定化手段；
- 也尝试过 training-domain weather augmentation；
- 导师当前明确要求：暂停继续做局部“小手术”和下一轮天气增强，先系统阅读约 10 篇 PPO 文献，理解“别人到底是怎么做 PPO、怎么形成方法创新的”。
- 导师同时强调一个核心判断/要求：**当前 PPO 的问题可能首先来自训练数据量和训练情景覆盖不足，因此应该重点考察文献中 PPO 到底使用了多大的训练数据量、多少环境交互步数、多少 episode、多少天气年/情景，以及扩大训练数据或训练域覆盖是否是常见且有效的做法。**
- 导师也认为：**不应把“所有随机种子都必须成功”作为算法可用的必要条件。** 因此本综述需要专门调查 PPO 文献通常如何处理随机种子、如何报告均值/方差/失败 run，以及什么程度的 seed robustness 才会被作者认为足够。

注意：以上两点要作为**需要用文献证据检验的研究假设/评估维度**，而不是预先认定为正确结论。必须区分：
1. 文献实际怎么做；
2. 文献是否证明“更多数据能解决 instability”；
3. 作者是否接受部分 seed 失败；
4. Codex 根据证据做出的判断。

**本轮不做新实验、不改代码、不训练模型。**
只做：文献获取、全文阅读、证据抽取、横向比较、方法版图整理。

核心问题不是“哪篇结果最好”，而是：

> **PPO 论文通常在哪些层面做创新？哪些只是 implementation trick，哪些能构成一个完整的方法框架？在农业/作物管理中，别人如何处理状态、动作、约束、奖励、环境异质性、长期规划与训练稳定性？**

---

# 1. 固定的10篇核心文献

请优先从出版社、arXiv、OpenReview、PMLR、NeurIPS Proceedings、PMC/J-STAGE 等合法公开来源获取全文 PDF。
不要使用 Sci-Hub 等来源。

## A. PPO基础与稳定性 / 方法层（4篇）

### Paper 1
John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov.
**Proximal Policy Optimization Algorithms.**
2017.
arXiv:1707.06347
https://arxiv.org/abs/1707.06347

目的：
- 搞清 PPO 原始设计到底是什么；
- clip surrogate、multiple epochs、KL penalty / clipping 的原始定位；
- 原论文到底有没有把 target KL / early stop 当核心算法。

### Paper 2
Logan Engstrom, Andrew Ilyas, Shibani Santurkar, Dimitris Tsipras, Firdaus Janoos, Larry Rudolph, Aleksander Madry.
**Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO.**
ICLR 2020.
arXiv:2005.12729
https://arxiv.org/abs/2005.12729

目的：
- 区分“算法创新”与“code-level optimization”；
- 看 seemingly minor implementation details 能多大程度决定 PPO 表现；
- 对当前项目中 KL guard、normalization、optimizer、early stop 等“小手术”形成参照。

### Paper 3
Yuhui Wang, Hao He, Xiaoyang Tan.
**Truly Proximal Policy Optimization.**
UAI 2020, PMLR 115:113–122.
https://proceedings.mlr.press/v115/wang20b.html

目的：
- 看一篇真正把“PPO更新不够proximal / trust region不严格”上升为方法问题的论文；
- 重点理解 TR-PPO-RB 的 rollback clipping 和 trust-region trigger；
- 分析为什么它能被包装成一个完整算法，而不仅是加一个 threshold。

### Paper 4
Chloe Ching-Yun Hsu, Celestine Mendler-Dünner, Moritz Hardt.
**Revisiting Design Choices in Proximal Policy Optimization.**
2020.
arXiv:2009.10897
https://arxiv.org/abs/2009.10897

目的：
- 看标准 PPO 在不同环境中的 failure modes；
- 重点看 surrogate objective、policy parameterization、KL regularization 等设计选择；
- 理解“benchmark上好用的默认设计 ≠ 普适设计”。

---

## B. 农业 / 作物管理中的 PPO（6篇）

### Paper 5
Romain Gautron, Emilio J. Padrón, Philippe Preux, Julien Bigot, Odalric-Ambrym Maillard, David Emukpere.
**gym-DSSAT: a crop model turned into a Reinforcement Learning environment.**
2022.
arXiv:2207.03270
https://arxiv.org/abs/2207.03270

目的：
- 这是当前项目最直接的上游文献；
- 确认 PPO 在 gym-DSSAT 里如何定义 state/action/reward/baseline；
- 看作者把创新放在算法还是环境接口 / crop simulator integration；
- 特别记录 PPO 是否只是 baseline。

### Paper 6
Matteo Turchetta, Luca Corinzia, Scott Sussex, Amanda Burton, Juan Herrera, Ioannis N. Athanasiadis, Joachim M. Buhmann, Andreas Krause.
**Learning Long-Term Crop Management Strategies with CyclesGym.**
NeurIPS 2022, Datasets and Benchmarks Track.
https://proceedings.neurips.cc/paper_files/paper/2022/hash/4a22ceafe2dd6e0d32df1f7c0a69ab68-Abstract.html

目的：
- 看别人如何把创新做在“问题定义 / simulator / long-horizon / multi-crop / weather generator / modular reward-action design”；
- 确认全文中 PPO 的具体角色与实现；
- 重点理解：不改 PPO 本身，也可以通过构建更大的决策问题形成有分量的方法贡献。

### Paper 7
Joseph Balderas, Dong Chen, Yanbo Huang, Li Wang, Ren-Cang Li.
**A comparative study of deep reinforcement learning for crop production management.**
Smart Agricultural Technology, 2025, 10:100853.
DOI: 10.1016/j.atech.2025.100853
https://www.sciencedirect.com/science/article/pii/S2772375525000863

目的：
- 与当前 gym-DSSAT 水肥任务高度接近；
- 比较 PPO 和 DQN 在 fertilization / irrigation / mixed management 的表现；
- 重点看公平比较怎么做、默认参数怎么设、baseline怎么设、PPO在哪些任务上失效或占优；
- 记录 seed、训练年份/情景、evaluation protocol。

### Paper 8
Bernard T. Agyeman, Benjamin Decard-Nelson, Jinfeng Liu, Sirish L. Shah.
**A semi-centralized multi-agent RL framework for efficient irrigation scheduling.**
Control Engineering Practice, 2025, 155:106183.
DOI: 10.1016/j.conengprac.2024.106183
arXiv:2408.08442

目的：
- 看别人如何把 PPO 嵌入层级式 / multi-agent architecture；
- coordinator 负责 timing、local agents 负责 amount；
- state augmentation 如何处理 non-stationarity；
- 重点判断创新主体是 PPO 本身还是决策架构。

### Paper 9
Muhammad Alkaff, Abdullah Basuhail, Yuslena Sari, Kamal Jambi.
**Resource-Constrained and Time-Aware Reinforcement Learning Framework for Sustainable Fertilization Strategies.**
Journal of Advanced Computational Intelligence and Intelligent Informatics, 2025, 29(6):1342–1357.
DOI: 10.20965/jaciii.2025.p1342
https://www.jstage.jst.go.jp/article/jaciii/29/6/29_1342/_article/-char/en

目的：
- 重点研究 TILARC-PPO：
  - time-aware
  - idle-biased action selection
  - Lagrangian resource constraints
  - resource-constrained PPO
- 这是与当前“施氮预算、时机、无操作动作、资源约束”非常直接相关的一篇；
- 分析它为什么是“框架式改进”，而不是单一小补丁。

### Paper 10
Ruipeng Tang, Jianxun Tang, Mohamad Sofian Abu Talip, Narendra Kumar Aridas, Binghong Guan.
**Reinforcement learning control method for greenhouse vegetable irrigation driven by dynamic clipping and negative incentive mechanism.**
Frontiers in Plant Science, 2025, 16:1632431.
DOI: 10.3389/fpls.2025.1632431
https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2025.1632431/full

目的：
- 重点研究 ENPPO：
  - dynamic clipping
  - negative incentive
  - stage/environment-sensitive control
- 与当前 fixed KL guard / policy update stability 问题非常接近；
- 必须批判性检查其 PPO 实现是否规范、ablation 是否充分、实验设计是否可信；
- 不因为“发表了”就默认方法严谨。

---

# 2. 文献核验要求

对每篇文献先做 bibliographic verification：

- title
- authors
- year
- venue/journal
- DOI/arXiv
- peer-reviewed status
- open-access source
- PDF path
- 是否真正使用 PPO
- PPO 是：
  - 主算法
  - baseline
  - framework中的一个组件
  - 被改进对象

如 Paper 6 等文献中 PPO 只在全文中出现，必须根据全文核实，不能只看摘要。

如果某篇无法合法取得全文：
1. 先找 arXiv / author manuscript / institutional repository；
2. 仍无全文则标记 `FULLTEXT_UNAVAILABLE`；
3. 不得编造；
4. 不要擅自换论文，先在报告中记录。

---

# 3. 每篇论文必须统一抽取的字段

为每篇论文建立一张 standardized evidence card，至少包括：

## 3.1 Problem
- 研究问题是什么？
- 农业对象 / benchmark 是什么？
- 为什么作者认为 vanilla PPO 不够？

## 3.2 Environment / simulator
- MuJoCo / Atari / DSSAT / Cycles / greenhouse / field model 等
- 是否真实数据、模拟数据、混合数据
- single-year / multi-year
- single-site / multi-site
- weather variability 如何处理

## 3.3 State
- state variables
- 是否含天气预报
- 是否含 crop state
- 是否做 normalization
- 是否做 state augmentation / representation learning

## 3.4 Action
- discrete / continuous / hybrid
- 水、氮分别怎么定义
- timing 与 amount 是否拆开
- 是否有 no-op / idle action
- 是否做 action masking
- 是否有预算与物理约束

## 3.5 Reward / objective
- yield
- profit
- water
- N
- environmental loss
- constraints
- penalty
- multi-objective
- sparse / dense / shaped reward

## 3.6 PPO configuration
尽量记录：
- network
- learning rate
- gamma
- lambda
- clip range
- entropy coefficient
- rollout length
- batch size
- epochs
- KL / target KL
- learning-rate schedule
- normalization
- seed count
- training budget

找不到必须写 `NR`，不能猜。

## 3.7 What exactly was changed?
必须把“创新”拆成以下类型，可多选：

- `CORE_PPO_OBJECTIVE`
- `UPDATE_CONSTRAINT`
- `NETWORK_ARCHITECTURE`
- `MULTI_AGENT_HIERARCHY`
- `STATE_REPRESENTATION`
- `ACTION_DESIGN`
- `REWARD_DESIGN`
- `CONSTRAINT_HANDLING`
- `DOMAIN_RANDOMIZATION`
- `CURRICULUM`
- `SIMULATOR / ENVIRONMENT`
- `LONG_HORIZON_FORMULATION`
- `HYPERPARAMETER / IMPLEMENTATION`
- `EVALUATION_PROTOCOL`

然后用一句话回答：

> **这篇文章真正的“方法发动机”是什么？**

## 3.8 Evidence strength
记录：
- baseline 数量
- 是否有 vanilla PPO
- 是否有 ablation
- seed 数量
- 是否报告 mean ± SD / CI
- 是否 held-out validation
- 是否跨 weather year / site
- 是否外部真实场景
- 是否公开代码
- 是否统计检验

## 3.9 Main result
只记录论文实际支持的结果，不放大。

## 3.10 Limitations
至少列出 2–4 个具体限制。

## 3.11 Relevance to current YC/gym-DSSAT project
回答：
- 哪个机制值得借鉴？
- 哪个问题与我们的 learned-then-lost 最接近？
- 哪些只是 engineering trick？
- 哪些可构成“比 fixed KL guard 更大的方法框架”？
- 哪些不适合直接搬到我们的离散水×氮联合动作环境？


## 3.12 Training data scale / scenario coverage / seed robustness（新增，必须重点抽取）

这是本轮综述的**重点字段**，每篇都尽可能抽取；找不到就写 `NR`，不得猜。

### A. 训练数据量 / 环境交互量
记录：
- total environment timesteps / interactions
- total episodes
- rollout length
- parallel environments 数量
- wall-clock training duration（若有）
- 每个 seed 的训练预算
- 是否多阶段训练 / curriculum
- 是否随着训练继续增加数据，而不是固定静态数据集

### B. 环境 / 情景覆盖
农业论文必须特别记录：
- training weather years 数量
- evaluation / held-out weather years 数量
- site 数量
- crop / cultivar 数量
- soil / initial-condition 数量
- climate / weather scenarios 数量
- 是否 synthetic weather / weather generator / domain randomization
- 是否每个 episode 随机采样 scenario
- 是否有 balanced sampling / curriculum / prioritized sampling
- 是否训练域和验证域严格分离

非农业 benchmark 则记录：
- environment/task 数量
- seeds × environments 的总训练规模
- 是否跨 task / domain / perturbation

### C. “更多数据是否解决问题”的证据
必须区分：
- 作者只是使用了更大训练预算；
- 作者做了 data-scale ablation；
- 作者明确比较了 smaller vs larger training budget；
- 作者证明更多环境交互改善最终性能；
- 作者证明更多情景多样性改善泛化；
- 作者证明更多数据改善 seed stability / collapse；
- **没有证据，只是默认训练得很久。**

给每篇一个：
`DATA_SCALE_EVIDENCE = DIRECT / INDIRECT / NONE`

并用一句话解释。

### D. Seed robustness / failure-run handling
记录：
- random seed 数量
- 是否报告所有 seeds
- 是否 mean ± SD / CI
- 是否存在明显失败 seed
- 是否剔除失败 seed
- 是否只报告 best seed / best checkpoint
- 是否按 median / IQM 等 robust aggregate
- 作者是否要求所有 seeds 成功
- 如果部分 seeds 失败，论文如何解释
- 是否有 statistical significance test

给每篇一个简短判断：
- `ALL_SEEDS_REQUIRED`
- `ROBUST_ON_AVERAGE`
- `MIXED_SEED_OUTCOMES_ACCEPTED`
- `SEED_REPORTING_INSUFFICIENT`

注意：
> 不要因为某篇论文只用了 3–5 个 seed，就自动认为“随机种子不重要”；也不要因为某一 seed 失败，就自动判算法失败。必须按该领域实际报告规范和论文证据判断。

---

# 4. 横向比较：不要做成“十篇摘要”

最终必须构建一张总表：

| Paper | PPO role | Problem | Main innovation | Innovation level | Training timesteps/episodes | Training scenarios / weather years | State | Action | Reward | Constraint | Stability method | Weather/domain handling | Seeds | Seed outcome reporting | Validation | Data-scale evidence | What we can learn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|

其中 `Innovation level` 必须按以下口径判定：

### Level 0 — Vanilla application
基本直接调用 PPO，只换环境/任务。

### Level 1 — Engineering / tuning
超参数、normalization、early stop、单阈值、简单 reward 调整等。

### Level 2 — Mechanism-level modification
修改 clipping / objective / trust region / constraint mechanism，并有针对性理论或消融证据。

### Level 3 — Framework-level innovation
多个相互配合的模块形成统一方法框架，例如：
- hierarchical / multi-agent
- resource-constrained + time-aware + action design
- simulator + long-horizon task formulation
- state representation + control architecture
等。

这不是论文质量评分，而是**创新所在层级**。

---

# 5. 必须回答的综合问题

最终综述必须专门回答以下问题：

1. 原始 PPO 的“proximal”到底靠什么实现？
2. clipping 是否真的能严格限制 policy update？
3. PPO instability 在文献里是怎么被理解和处理的？
4. KL divergence / target KL / early stopping 在经典 PPO 文献中是什么地位？
5. fixed KL guard 更像 Level 1 还是 Level 2？为什么？
6. 别人的“PPO改进”要做到什么程度，才从小手术变成 method contribution？
7. 农业 PPO 文献的创新主要集中在哪里：
   - PPO objective
   - reward
   - constraints
   - state
   - action
   - multi-agent
   - simulator / environment
   - long-horizon formulation
8. 农业文献如何处理天气异质性 / climate variability？
9. 水肥联合决策为什么比单灌溉 / 单施肥更难？
10. 对当前 YC 项目，最值得继续关注的 3–5 个“方法级方向”是什么？
    - 只根据这 10 篇文献的证据总结；
    - 本轮不要自动设计或运行新实验。

11. **PPO 文献通常到底用了多大训练数据量？**
    - environment steps / episodes 大致是什么量级？
    - 农业 PPO 使用多少 weather years / scenarios / sites？
    - 当前 YC 的 100K steps、10 个历史训练年（以及既有 60-scenario augmentation）放在这些文献中属于偏小、常见还是偏大？
    - 只能在“可比口径”下比较；不同 environment 的 timestep 成本不同，禁止直接用数字大小粗暴排名。

12. **“扩大训练数据量就能解决当前 learned-then-lost / seed instability”这一判断，文献支持到什么程度？**
    必须把结论分成：
    - 有直接 data-scale ablation 支持；
    - 只有间接支持；
    - 没有证据；
    - 有反例 / 更多训练反而可能继续退化。
    特别注意：
    > PPO 是 on-policy RL，所谓“数据量”与监督学习里的固定样本量不是同一个概念。要区分更多 environment interactions、更多 scenario diversity、更多 independent seeds、以及更长 training horizon。

13. **PPO 文献通常如何看待 random seeds？**
    - 是否要求所有 seeds 都成功？
    - 常见 seed 数量是多少？
    - 论文更关注 average performance、variance、median/IQM，还是每个 seed 的绝对成功？
    - 失败 seed 在高质量论文中通常如何处理？
    - 我们当前“5/6 曾学到高产，但部分后期丢失”的现象应该如何按文献规范表述，而不是自行规定“所有 seed 必须成功”。

14. **数据规模与算法机制之间是什么关系？**
    - 哪些论文把问题归因于 insufficient data / coverage？
    - 哪些论文即使数据量很大，仍然需要 objective / trust region / architecture / constraint 等算法改进？
    - 是否存在“扩大数据”与“改算法”并非二选一、而是解决不同问题的证据？

---

# 6. 对当前项目特别关注的比较点

请专门做一节：

## “Current YC PPO vs literature”

当前项目特征：
- crop simulator: gym-DSSAT / DSSAT
- maize
- irrigation + nitrogen joint management
- discrete joint action grid
- action masking / resource budgets
- daily state feedback
- weather-year heterogeneity
- observed learned-then-lost / policy degradation
- stochastic continuation dependence
- fixed KL guard only showed conditional / trajectory-specific promise
- weather-domain augmentation previously explored
- advisor认为局部 KL guard 属于“小手术”，要求先看文献

不要评价导师。
只回答：

> 从文献标准看，我们当前工作的“问题”是否真实存在？
> 已有 fixed KL guard 属于哪种创新层级？
> 哪些论文展示了更完整的方法组织方式？
> 当前训练数据规模 / scenario coverage 与文献相比处在什么位置？
> 是否有证据支持“主要问题就是数据量不够”？
> 文献是否要求所有 random seeds 都成功？如果不是，通常采用什么稳定性标准？

### 当前项目的数据规模背景（供对照，不代表结论）
- YC Original PPO：
  - train years = 2004–2013，共 10 个历史训练年
  - validation years = 2014–2023，共 10 个 held-out 年
  - training budget = 100K timesteps / seed
- YC V1 weather-domain augmentation（既有工作，仅用于文献尺度对照）：
  - 10 个训练源年 × 6 个完整天气情景 = 60 个 training scenarios
  - validation 仍为 2014–2023 原始 held-out weather
- 多 seed / continuation 结果已经显示 stochastic variation 与 learned-then-lost，但本轮不重新分析实验。

比较时必须避免错误等价：
- 100K crop-model timesteps ≠ 100K Atari/MuJoCo timesteps 的信息量完全相同；
- 60 weather scenarios ≠ 60 independent field experiments；
- on-policy RL 的“数据量”不能简单套用 supervised learning 的样本量逻辑。

---

# 7. 输出文件

建立独立目录，例如：

```text
literature/ppo_review_10papers/
├── pdf/
├── notes/
├── tables/
└── docs/
```

必须输出：

### 7.1 文献清单
`docs/ppo_10paper_bibliography.md`

### 7.2 每篇论文笔记
`notes/01_*.md` ... `notes/10_*.md`

每篇至少包含：
- citation
- 研究问题
- 方法
- PPO具体做法
- 创新发动机
- 实验设计
- 结果
- 局限
- 对当前项目的启示

### 7.3 总比较表
`tables/ppo_10paper_comparison.csv`

### 7.4 创新分类表
`tables/ppo_innovation_taxonomy.csv`

### 7.5 数据规模与随机种子对照表（新增，必须）
`tables/ppo_data_scale_seed_robustness.csv`

至少包含：
- paper
- environment
- total_timesteps
- episodes
- parallel_envs
- training_weather_years
- training_scenarios
- sites
- domain_randomization
- seed_count
- all_seeds_reported
- failed_seeds_reported
- aggregate_metric
- data_scale_ablation
- data_scale_evidence
- notes

### 7.6 最终中文综述
`docs/ppo_10paper_synthesis_cn.md`

结构建议：

1. 为什么重新看 PPO 文献
2. PPO 原始机制
3. PPO 稳定性与 implementation 问题
4. 真正的方法级 PPO 改进长什么样
5. PPO 在 crop management 中是怎么被使用的
6. 农业论文主要在哪些层面创新
7. 十篇横向对照
8. Current YC PPO vs literature
9. 数据规模：别人到底训练了多少，扩大数据是否真能解释稳定性
10. Random seed：高质量 PPO 论文如何定义“稳定”
11. Current YC PPO vs literature
12. 3–5 个值得进一步讨论的方法级方向
13. 本综述的证据边界

---

# 8. 质量要求

非常重要：

1. **全文优先**，不能只根据摘要写长篇总结。
2. 每个关键判断要注明来自正文哪个 section / table / figure。
3. 不要把作者自称“novel”直接当成有效创新。
4. 要区分：
   - 作者声称
   - 实验证据支持
   - Codex自己的判断
5. 特别检查：
   - seed数量
   - held-out validation
   - ablation
   - baseline公平性
   - 是否只挑最佳run
6. 不要因为文章属于农业领域就降低方法学审查标准。
7. 不要因为是顶会文章就默认它对当前农业任务可直接迁移。
8. 如果发现论文内部存在 PPO 实现不规范、实验设计薄弱或结论过度外推，明确指出。
9. 不做新训练、不运行我们的 PPO、不改项目代码。
10. 本轮先不生成最终组会 PPT；先把文献证据整理扎实。

---

# 9. 最终回复格式

完成后只简洁报告：

```text
A. 10篇论文全文获取状态
B. 10篇论文清单
C. 输出文件路径
D. 最重要的5条跨论文发现
E. 哪3篇与当前YC问题最相关
F. 哪3篇最能回答“别人怎么把PPO做成方法创新”
G. 未能核实或证据不足的地方
```
