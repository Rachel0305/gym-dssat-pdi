# Task 185：SYA PPO 训练日志漂移审计记录

> 本实验用于回答导师要求的“为什么 PPO 会出现后期固定、低质量策略”。  
> 它不重新训练、不重新跑 DSSAT，只解析 task 177 已有训练日志，并与 task 182/183/184 的诊断结论拼接。

## 1. 实验身份

- task ID 与名称：`185_sya_ppo_training_log_drift_audit`
- 日期：2026-08-20
- 站点、作物：SYA，玉米
- PPO 来源：task 177，`177_sya_dense_yield_credit_smoke2k`
- PPO seed：0
- 对比 checkpoint：1000、2000
- 天气情景：基于 2005 年天气构造的 6 个降雨扰动情景
  - 2005：`original`
  - 2006：`early_dry`
  - 2007：`mid_dry`
  - 2008：`late_dry`
  - 2009：`early_wet`
  - 2010：`mid_wet`
- training 或 read-only evaluation：read-only audit；没有训练 PPO
- 状态：completed

## 2. 本实验想回答什么

本实验只回答一个可证伪问题：

> task 177 的 PPO 从 checkpoint 1000 的后期 no-op 漂到 checkpoint 2000 的固定 `I45/N0`，训练日志是否支持“训练太短、情景采样不足、更新信号弱、缺少 checkpoint gate”等原因？

换句话说，本实验查的是 PPO “为什么会漂到这个策略”，不是再去验证这个策略有没有收益。

## 3. 本实验不回答什么

本实验不回答：

- 不证明 PPO 永远学不会；
- 不证明 20K 或多 seed 一定失败；
- 不证明某一个 rollout batch 的 advantage 一定错误；
- 不直接复原 PPO rollout buffer；
- 不修改 reward、observation、weather、action mask、action grid、品种、土壤或管理；
- 不重新训练、不重新跑 DSSAT。

## 4. 与前序实验的关系

- task 177：当前待诊断 PPO。训练 2K timesteps，checkpoint 1000/2000。
- task 182：删除 checkpoint 2000 的 DAP97/104 实际灌水事件后，profit/reward 均改善，说明后期 `I45/N0` 是低价值动作。
- task 183：DAP97/104 的 `I45/N0` 不是 mask 强迫，也不是高概率坍缩，而是接近均匀概率下的 deterministic argmax 漂移。
- task 184：checkpoint 2000 的 `I45/N0` 大多数情况下不被 one-step critic TD proxy 支持。

本次 task 185 补的是训练过程证据：为什么会产生这种 drift。

## 5. 使用的代码、prompt 与配置

| 类型 | 路径 | 作用 |
|---|---|---|
| prompt | `prompts/2026-08-20_sya_ppo_training_log_drift_audit.md` | 定义实验问题、输入、指标和解释边界 |
| config | `configs/185_sya_ppo_training_log_drift_audit.json` | 指定 task177 输入路径、checkpoint、阈值和 read-only 约束 |
| 主脚本 | `src/run_185_sya_ppo_training_log_drift_audit.py` | 解析 TensorBoard scalar、训练情景采样日志、checkpoint 行为表，并输出审计结果 |

实际执行命令：

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_185_sya_ppo_training_log_drift_audit.py --config configs/185_sya_ppo_training_log_drift_audit.json
```

## 6. 输入数据与模型

| 输入 | 路径 | 用途 | 校验状态 |
|---|---|---|---|
| task177 结果 JSON | `benchmark_results/177_sya_dense_yield_credit_smoke2k/177_result.json` | 读取训练步数、reward 设置、validation 状态 | 已读取 |
| TensorBoard event | `benchmark_results/177_sya_dense_yield_credit_smoke2k/tensorboard/SYA/MaskablePPO_1/events.out.tfevents.1787183685.b2fd6726c8c1.78484.0` | 解析 PPO 训练指标 | 已读取，9052 bytes |
| 训练情景切换日志 | `benchmark_results/177_sya_dense_yield_credit_smoke2k/logs/032_22_SYA_training_year_switch_log.csv` | 读取训练 episode 实际采样顺序 | 已读取 |
| 情景 reset 计数 | `benchmark_results/177_sya_dense_yield_credit_smoke2k/logs/032_22_training_year_reset_counts.csv` | 统计每个情景训练次数 | 已读取 |
| scenario episode metrics | `benchmark_results/177_sya_dense_yield_credit_smoke2k/evaluation/177_scenario_episode_metrics.csv` | 汇总 checkpoint 1000/2000 的动作、产量、资源和 reward | 已读取 |
| action change summary | `benchmark_results/177_sya_dense_yield_credit_smoke2k/evaluation/177_action_change_summary.csv` | 读取动作变化率和 action-response 状态 | 已读取 |
| task183 解释 JSON | `benchmark_results/183_sya_ppo_decision_point_rootcause_audit/183_interpretation_addendum.json` | 拼接 mask/概率漂移证据 | 已读取 |
| task184 解释 JSON | `benchmark_results/184_sya_ppo_critic_td_action_value_audit/184_interpretation_addendum.json` | 拼接 critic TD 证据 | 已读取 |

## 7. 实验设计与实际运行过程

### 7.1 TensorBoard 指标解析

解析的 scalar tags：

- `rollout/ep_len_mean`
- `rollout/ep_rew_mean`
- `time/fps`
- `train/approx_kl`
- `train/clip_fraction`
- `train/clip_range`
- `train/entropy_loss`
- `train/explained_variance`
- `train/learning_rate`
- `train/loss`
- `train/policy_gradient_loss`
- `train/value_loss`

每个指标记录：

- 首次值；
- 末次值；
- 最小值、最大值、均值；
- checkpoint 1000 附近值；
- checkpoint 2000 附近值。

由于 TensorBoard 的 step 是 rollout 步长记录，checkpoint 1000 最近对应 step 1008，checkpoint 2000 最近对应 step 2016。

### 7.2 训练情景采样审计

读取 task 177 的训练 year switch log 和 reset counts，统计 6 个天气情景在 2K smoke 中实际被训练采样的次数。

### 7.3 checkpoint 行为审计

读取 task177 的 evaluation 输出，比较 checkpoint 1000 与 2000 的完整动作模板：

- checkpoint 1000：早期多次小灌水和施氮；
- checkpoint 2000：DAP0 一次施氮/灌水，后期 DAP97/104 固定灌水。

### 7.4 与 task 183/184 拼接

把训练日志结果和前序机制诊断拼接：

- task183：小概率差异导致 argmax 漂移；
- task184：actor 的 I45 大多数不被 local critic TD 支持；
- task185：训练很短、情景采样不均衡、更新很弱、缺少验证 gate。

## 8. 失败、修正与偏差

- 本次脚本运行成功；
- 未重新训练；
- 未重新跑 DSSAT；
- 未修改 task177 的任何原始结果；
- 本实验只能读取已有 TensorBoard summary，不能复原训练 rollout buffer 中每一步的 advantage。

## 9. 输出文件

| 输出路径 | 内容 | 类型 |
|---|---|---|
| `benchmark_results/185_sya_ppo_training_log_drift_audit/185_training_log_audit_summary.json` | task185 总结、primary label、关键 evidence 和解释 | 派生审计 |
| `benchmark_results/185_sya_ppo_training_log_drift_audit/evaluation/185_tensorboard_scalars.csv` | TensorBoard 原始 scalar 展开表 | 原始解析 |
| `benchmark_results/185_sya_ppo_training_log_drift_audit/evaluation/185_scalar_trends.csv` | 每个 scalar 的趋势摘要 | 派生审计 |
| `benchmark_results/185_sya_ppo_training_log_drift_audit/evaluation/185_checkpoint_nearest_scalars.csv` | checkpoint 1000/2000 附近的 scalar 值 | 派生审计 |
| `benchmark_results/185_sya_ppo_training_log_drift_audit/evaluation/185_training_scenario_coverage.csv` | 6 个天气情景的训练采样次数 | 派生审计 |
| `benchmark_results/185_sya_ppo_training_log_drift_audit/evaluation/185_checkpoint_behavior_summary.csv` | checkpoint 1000/2000 的动作模板和平均指标 | 派生审计 |
| `benchmark_results/185_sya_ppo_training_log_drift_audit/evaluation/185_training_red_flags.csv` | 红旗/原因清单 | 派生审计 |
| `benchmark_results/185_sya_ppo_training_log_drift_audit/logs/185_training_year_switch_log_copy.csv` | task177 训练情景顺序复制件 | 原始日志复制 |

## 10. 质量控制

- 输入 provenance：
  - 所有输入均来自 task177、task183、task184 已完成输出；
  - 本实验不创建新 DSSAT 环境、不重新渲染天气文件。
- 是否训练：
  - `training_executed = false`。
- 是否跑 DSSAT：
  - `rerun_dssat = false`。
- TensorBoard：
  - event file 成功读取；
  - scalar tags 完整解析。
- checkpoint 对齐：
  - checkpoint 1000 使用 nearest TensorBoard step 1008；
  - checkpoint 2000 使用 nearest TensorBoard step 2016。
- 情景采样：
  - 从 task177 的 reset counts 读取，而不是从文件名推断。

## 11. 结果

### 11.1 主结论标签

```text
short_imbalanced_training_plus_weak_updates_no_validation_gate
```

含义：

当前证据支持：task177 的 PPO 后期固定 `I45/N0` 更像是由“训练太短 + 情景采样不均衡 + 策略更新很弱/近乎平局 + 缺少 checkpoint gate”共同导致，而不是 mask 强迫、强概率坍缩或 critic 明确支持 I45。

### 11.2 训练长度与情景采样

task177 请求训练步数为 2000，TensorBoard 最后记录 step 为 2016，这是 SB3 按 rollout 步长记录导致的正常现象。

但实际训练 episode 只有 15 个：

| 情景 key | 天气情景 | episode count |
|---:|---|---:|
| 2005 | original | 3 |
| 2006 | early_dry | 3 |
| 2007 | mid_dry | 0 |
| 2008 | late_dry | 5 |
| 2009 | early_wet | 1 |
| 2010 | mid_wet | 3 |

关键问题：

- `mid_dry` 在训练中 0 次出现；
- `early_wet` 只出现 1 次；
- `late_dry` 出现 5 次；
- 6 个情景采样并不均衡。

解释：

这直接削弱了“PPO 已经见过足够多天气扰动情景，因此应该学会情景化管理”的前提。至少对 task177 这个 2K smoke 来说，这个前提不成立。

### 11.3 PPO 更新强度

关键训练指标：

| 指标 | 首次值 | checkpoint 1000 附近 | checkpoint 2000 附近/末次 | 解释 |
|---|---:|---:|---:|---|
| `train/approx_kl` | 9.17e-05 | 3.83e-05 | 1.52e-05 | 极小，策略更新幅度很弱 |
| `train/clip_fraction` | 0 | 0 | 0 | PPO clipping 没被触发 |
| `train/policy_gradient_loss` | -0.00179 | -0.00130 | -0.000254 | policy 梯度信号很小 |
| `train/learning_rate` | 0.0003 | 0.0003 | 0.0003 | 学习率未变化 |

解释：

- 这不是那种“策略被巨大 PPO 更新猛推到某个动作”的典型情况；
- 更像是 actor 在很小的概率差异中缓慢漂移；
- 这与 task183 看到的 `I45` 与 no-op 只有约 0.002–0.006 的概率差一致。

### 11.4 critic/value 训练状态

| 指标 | 首次值 | checkpoint 1000 附近 | checkpoint 2000 附近/末次 | 解释 |
|---|---:|---:|---:|---|
| `train/explained_variance` | -1.113 | 0.691 | 0.711 | 早期很差，后期改善 |
| `train/value_loss` | 1.089 | 0.0493 | 0.0565 | 总体下降，无明显数值发散 |
| `train/loss` | 0.422 | 0.0129 | 0.0214 | 总体下降，但末端略升 |

解释：

- 训练日志不支持“critic 数值爆炸式崩溃”；
- 但是 task184 已经证明，在 DAP97/104 的目标状态上，checkpoint 2000 的 local one-step TD 大多数不支持 `I45/N0`；
- 因此更准确的表述是：critic 全局训练指标看起来没有崩，但 actor 最终动作与局部 TD 判断出现了不一致。

### 11.5 训练 reward

| 指标 | 首次值 | checkpoint 1000 附近 | checkpoint 2000 附近/末次 | 变化 |
|---|---:|---:|---:|---:|
| `rollout/ep_rew_mean` | 0.7187 | 0.8132 | 0.8297 | +0.1110 |

解释：

训练 episode reward 是上升的，但这不能直接证明 checkpoint 2000 的 DAP97/104 `I45/N0` 是好动作，因为：

1. task177 没有正式 validation gate；
2. task177 的 `validation_executed = false`；
3. task177 的 `action_response_passed = false`；
4. 训练均值是整季/多 episode 汇总，可能被 DAP0 施氮减少、产量变化或其他阶段主导；
5. task182 已经显示删除 DAP97/104 的后期灌水事件后 profit/reward 更好。

所以这里不能说“reward 上升，所以 PPO 策略合理”。只能说训练目标均值在 smoke 内上升，但没有通过独立验证证明后期动作合理。

### 11.6 checkpoint 行为变化

task177 evaluation 中，两个 checkpoint 的动作模板如下：

| checkpoint | unique action sequence | mean final GRNWT | mean profit | mean irrigation | mean N | mean PFP_N |
|---:|---|---:|---:|---:|---:|---:|
| 1000 | `DAP0 I30/N80; DAP8 I0/N120; DAP9 I15/N0; DAP16 I15/N0; DAP23 I15/N0; DAP31 I15/N0; DAP38 I15/N0` | 9578.61 | 9147.11 | 105 | 200 | 47.89 |
| 2000 | `DAP0 I15/N120; DAP97 I45/N0; DAP104 I45/N0` | 9618.99 | 9313.89 | 105 | 120 | 80.16 |

注意解释边界：

- checkpoint 2000 的平均 profit 高于 checkpoint 1000，主要与总施氮从 200 降到 120 有关；
- 这不能证明 DAP97/104 的灌水是有益的；
- task182 的“删除后期灌水事件”已经显示：在固定其他动作情况下，去掉 DAP97/104 的 `I45/N0` 会进一步提高 profit/reward。

因此 checkpoint 2000 不是“整体一无是处”，而是“里面包含了低价值后期固定灌水动作”。

## 12. 本次实验结论

### 12.1 可以得出的结论

1. task177 的 2K smoke 训练太短：只有约 15 个 training episodes。
2. 6 个天气情景采样不均衡：`mid_dry` 训练中 0 次出现，`early_wet` 只出现 1 次。
3. PPO 更新幅度很弱：`approx_kl` 最大仅约 `9.17e-05`，`clip_fraction` 全程为 0。
4. 没有明显 critic 数值崩溃：`explained_variance` 从负值改善到约 0.71，`value_loss` 总体下降。
5. checkpoint 2000 不是通过正式 validation 或 action-response gate 选出来的：`validation_executed = false`，`action_response_passed = false`。
6. 结合 task183/184，当前更合理的解释是：
   - actor 在小概率差异下漂到 `I45/N0`；
   - 这个漂移没有被 validation gate 拦住；
   - 也没有得到大多数目标状态的 local critic TD 支持；
   - 短训练和情景采样不足使天气增强并没有真正形成稳健情景化策略。

### 12.2 不能得出的结论

1. 不能说 PPO 原理上不能学会；
2. 不能说长训练一定无效；
3. 不能说所有灌水动作都应该删除；
4. 不能说训练过程中某一个具体 advantage 值必然错误；
5. 不能用 task177 的训练 reward 上升证明 checkpoint 2000 是可发表的最优策略。

### 12.3 对 PPO 策略坍缩/固定的含义

目前已经排除/支持的原因如下：

| 候选原因 | 当前证据状态 | 来自 task |
|---|---|---|
| action mask 强迫 I45 | 基本排除，no-op 合法 | task183 |
| 高概率单动作坍缩 | 基本排除，DAP97/104 局部 entropy 接近均匀 | task183 |
| 天气完全没进入 observation | 不能简单说完全没进入；但目标日概率几乎不随情景变 | task178/183 |
| critic 明确支持 I45 | 大多数情况下不支持 | task184 |
| 训练太短 | 支持，只有 15 个 episode | task185 |
| 情景采样不足/不均衡 | 支持，mid_dry 为 0 次 | task185 |
| PPO 更新信号很弱 | 支持，KL 极小、clip_fraction 为 0 | task185 |
| 缺少 checkpoint gate | 支持，validation/action-response gate 未通过或未执行 | task177/task185 |

## 13. 下一步与决策 gate

下一步不建议直接把训练拉到 20K 当作“修复”。更合理的是先做一个最小可解释 rerun：

1. 保持 reward、weather、observation、action mask、action grid 不变；
2. 只增加训练过程 callback 记录：
   - 每个 rollout 的情景 key；
   - 每个 rollout 的 episode reward；
   - actor 在 DAP97/104 或相邻状态的 action probability；
   - critic value；
   - advantage/return 的摘要；
   - checkpoint 的 action template；
3. 保证 6 个天气情景均衡采样；
4. 先 2K 或 5K smoke，不直接 20K；
5. checkpoint 选择必须设置 gate：
   - action 不应只是固定模板；
   - 天气情景应导致可解释的动作或概率响应；
   - 删除实际灌水事件不能系统性提高 reward/profit；
   - DAP97/104 这种低价值动作应被拦截。

如果这个“均衡采样 + 详细 callback + gate”的 smoke 仍然出现近乎随机 argmax 漂移，就说明问题更可能在 reward/action space/observation 设计，而不是训练步数。

## 14. 复现命令

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_185_sya_ppo_training_log_drift_audit.py --config configs/185_sya_ppo_training_log_drift_audit.json
```

快速查看结果：

```powershell
Get-Content -LiteralPath benchmark_results/185_sya_ppo_training_log_drift_audit/185_training_log_audit_summary.json
Get-Content -LiteralPath benchmark_results/185_sya_ppo_training_log_drift_audit/evaluation/185_training_scenario_coverage.csv
Get-Content -LiteralPath benchmark_results/185_sya_ppo_training_log_drift_audit/evaluation/185_training_red_flags.csv
Get-Content -LiteralPath benchmark_results/185_sya_ppo_training_log_drift_audit/evaluation/185_scalar_trends.csv
```

## 15. 权威结果顺序

若不同文件之间出现冲突，按以下顺序判断：

1. task177 原始 TensorBoard event；
2. task177 原始训练情景日志；
3. task177 原始 evaluation CSV；
4. task185 解析 CSV；
5. task185 summary JSON；
6. 本 Markdown 解释记录。

本 Markdown 是解释性记录；若与原始 CSV 数值冲突，以原始 CSV/JSON 为准。
