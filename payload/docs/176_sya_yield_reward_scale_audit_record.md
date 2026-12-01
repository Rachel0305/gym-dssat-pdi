# Task 176：SYA 终点产量奖励系数与尺度审计记录

> 只读审计；没有重新训练 PPO，也没有修改 reward、环境或原始输出。

## 运行时 provenance

- reward 配置：`experiments/ppo_observed_years/config_032_00_free_timing_stress_aware_ppo_dqn_smoke.yaml`。
- reward 代码：`src/run_free_timing_stress_aware_ppo_dqn_smoke_032_00.py`。
- 172/174 共审计 `24` 个 daily 文件。
- 有效 `yield_coef`：`0.158`。
- 有效 `reward_scale`：`0.001`。

## 结果

- 终点产量项非终止行非零数：`0`。
- 所有文件的终点产量系数重构最大误差：`2.7755576e-17`。
- 所有文件的 reward scale 公式重构最大误差：`2.220446e-16`。
- 所有文件的 reward scale 运行时漂移最大误差：`0`。
- 终点产量项是否只出现在 done 行：`True`。

## 解释边界

- 如果终点项只在 done 行出现，说明当前 reward 对产量的反馈是稀疏的，可能增加信用分配难度。
- 这不是 PPO 策略坍缩的充分证明；它只说明 reward 的产量反馈发生得晚。还需要结合 action diversity、优势估计和动作反事实检查。
- `reward_scale=0.001` 是全体 reward 的统一缩放；在理想实现中它不会改变最优策略排序，但会改变数值梯度/优势的量级，因此仍应记录。

## 下一步

- 若要验证稀疏终点奖励是否参与策略固定，下一项应是只改变终点产量奖励时序/信用分配方式的 2K 消融；不要把 reward_scale 统一缩放本身当成原因。
- 本任务没有启动新的 PPO 训练。

## 输出

- `benchmark_results/176_sya_yield_reward_scale_audit/176_runtime_reward_config.json`
- `benchmark_results/176_sya_yield_reward_scale_audit/176_yield_timing_by_episode.csv`
- `benchmark_results/176_sya_yield_reward_scale_audit/176_reward_scale_consistency.csv`
- `benchmark_results/176_sya_yield_reward_scale_audit/176_sya_yield_reward_scale_audit.json`
