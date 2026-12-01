# 042_07 SYA lowIC teacher-vs-PPO 模板化根因审计

## 背景

042_02 在 SYA lowIC 上加入了基础观测归一化、天气/短期预报特征和氮胁迫过程惩罚，并使用 041_04 balanced teacher warm-start。

042_04 和 042_05 随后发现：75K checkpoint 在终值指标上较好，但 2014--2023 十个验证年份的非零动作序列高度模板化，灌溉/施肥总量、事件数和事件 DAP 几乎不随年份天气变化。

042_06 将“终值指标 + 天气响应性 guardrail”用于 checkpoint 选择，结论为没有任何 checkpoint 同时通过 endpoint 和 response guardrail。

因此，在继续修改 reward 或训练超参数之前，需要先回答一个根因问题：

> PPO 模板化，是因为 041_02 teacher 数据本身就是模板化；还是因为 teacher 有跨年差异，但 PPO/BC/PPO 后续优化把这些差异压扁成了模板？

## 本任务只做什么

本任务只读取已经存在的 041_02 teacher 数据、042_04/042_05 PPO 行为审计结果，不训练模型，不调用 DSSAT，不修改任何输入数据。

## 输入

- `benchmark_results/041_02_sya_lowIC_layered_teacher_imitation_dataset/tables/041_02_selected_teacher_trajectories.csv`
- `benchmark_results/041_02_sya_lowIC_layered_teacher_imitation_dataset/tables/041_02_imitation_action_days.csv`
- `benchmark_results/042_04_sya_lowIC_04202_weather_responsiveness_audit/tables/042_04_action_diversity_by_checkpoint.csv`
- `benchmark_results/042_05_sya_lowIC_04202_checkpoint_weather_response_guardrail/tables/042_05_checkpoint_response_guardrail_summary.csv`
- `benchmark_results/042_05_sya_lowIC_04202_checkpoint_weather_response_guardrail/tables/042_05_event_position_variability.csv`

## 输出

- teacher 每年动作签名、总水氮、事件数、事件 DAP 的差异表；
- teacher 与 PPO 75K 的模板化指标对比表；
- 042_07 实验记录 MD；
- 机器可读 JSON 结果。

## 判定分支

- A：`teacher_template_like`
  - teacher 非零动作签名唯一数 <= 1，或 teacher 总灌溉/总施氮标准差接近 0。
  - 下一步：先重建 weather-conditioned teacher 数据，而不是改 PPO。

- B：`ppo_collapsed_diverse_teacher`
  - teacher 跨年动作明显多样，但 PPO 75K 非零动作签名唯一数为 1，且 PPO 75K 总水/总氮或事件 DAP 标准差为 0。
  - 下一步：不能再说“teacher 没给天气差异”，问题在 BC/PPO 训练目标或 checkpoint 选择没有保留 teacher 的跨年差异。下一步应改训练目标或 BC 约束，让策略保留/学习天气响应性。

- C：`insufficient_existing_evidence`
  - 必要输入缺失，或无法可靠计算 teacher/PPO 对比。
  - 下一步：停止，不做训练，先补齐审计数据。

## 纪律

本任务不允许根据结果现场修改阈值，不允许启动训练，不允许调用 DSSAT。
