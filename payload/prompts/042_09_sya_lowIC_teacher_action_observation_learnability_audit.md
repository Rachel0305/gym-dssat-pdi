# 042_09 SYA lowIC teacher 动作是否可由当前 observation 学到

## 背景

042_07 证明 041_02 teacher 轨迹不是模板化的；042_08 进一步证明，不管使用 balanced BC、弱 balanced BC，还是自然分布 BC，BC 初始化策略都无法保留 teacher 的跨年差异。

因此下一步不是继续调 PPO 步数或 checkpoint，而是检查一个更基础的问题：

> 当前 observation 是否足以解释 teacher 在不同年份给出的不同动作？

如果 teacher 动作差异主要依赖当前 observation 中没有的信息，或者非零动作样本太少、标签太稀疏，那么 PPO/BC 学成模板就是预期现象。

## 输入

- `benchmark_results/042_08_sya_lowIC_bc_warmstart_diversity_variants/bc_dataset/042_08_bc_dataset.npz`
- `benchmark_results/042_08_sya_lowIC_bc_warmstart_diversity_variants/bc_dataset/042_08_bc_dataset_meta.csv`

这份 BC dataset 来自 042_02 的归一化基础观测 + 天气/短期预报特征。

## 本任务做什么

本任务不训练 PPO，不调用 DSSAT，只用轻量监督模型做可学习性审计：

1. 数据形状和动作不平衡审计；
2. leave-one-year-out 二分类审计：能不能从 observation 判断“今天是否应该有非零操作”；
3. leave-one-year-out 多分类审计：在非零操作日，能不能判断具体 action；
4. DAP 层面的标签冲突审计：同一 DAP/相近阶段是否在不同年份给出多个不同动作；
5. 输出是否允许继续改 PPO 训练目标的分支判断。

## 预注册判据

### A：`observation_supports_teacher_action_learning`

同时满足：

- 非零动作二分类 leave-one-year-out balanced accuracy >= 0.70；
- 非零动作多分类 macro-F1 比 majority baseline 至少高 0.15；
- 非零动作多分类 macro-F1 >= 0.40。

下一步：可以继续设计保留响应性的 PPO/BC 训练目标。

### B：`nonzero_timing_learnable_but_action_identity_weak`

满足：

- 二分类 balanced accuracy >= 0.70；
- 但多分类 macro-F1 未达到 A。

下一步：动作身份/剂量标签可能不够可学，应先考虑把学习目标拆成“是否操作”和“操作剂量”两个层级，或重构 teacher 标签。

### C：`current_observation_teacher_labels_not_reliably_learnable`

不满足上述条件。

下一步：不能继续只靠当前 observation + BC/PPO 训练硬推。应考虑增加更能解释决策的状态变量、重新设计 teacher 标签，或采用分层策略。

## 纪律

- 不根据结果修改阈值；
- 不用本任务选择 checkpoint；
- 不把监督小模型当最终策略，只作为可学习性诊断。
