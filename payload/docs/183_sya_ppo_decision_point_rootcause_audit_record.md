# Task 183：SYA PPO DAP97/104 决策点根因审计记录

## 1. 实验身份

- 实验编号：`183_sya_ppo_decision_point_rootcause_audit`
- 执行日期：2026-08-20
- 站点：SYA（SY）
- 作物与年份：玉米，所有情景均模拟真实源年份 2005
- PPO 来源：task 177，seed 0，checkpoint 1000 与 2000
- 运行模式：只读 policy audit；没有训练 PPO
- 最终状态：completed，24 个关键决策点，384 条动作概率记录

## 2. 本实验想回答什么

本实验只回答下面这个问题：

> task 177 的单一 PPO 为什么会在 6 个天气增强情景下固定选择 DAP 97 和 DAP 104 的 `I45/N0`，而 task 182 又显示删除这些灌水后 profit/reward 更好？

## 3. 本实验不回答什么

本实验不是以下问题：

- 不是重新训练 PPO；
- 不是新的动作收益估计，动作收益以 task 182 的全季消融为准；
- 不是验证所有 DAP 的策略合理性；
- 不是闭环补偿实验；
- 不是证明天气增强整体无效。

本实验只看 DAP 97/104 决策前，PPO 的 observation、action mask 和 policy probability。

## 4. 与前序实验的关系

- task 177：训练出本次审计对象，即一个在 6 个 2005 天气增强情景上训练的 PPO。
- task 178：确认真实 6 个天气情景没有诱导 PPO 实际动作变化。
- task 182：确认 PPO-2000 的 DAP 97/104 后期灌水在固定后续动作表下不划算，删除后 profit/reward 全部更好。
- task 183：进一步解释 PPO 为什么在关键决策点仍然选择这些低价值动作。

本次只改变“读取并记录 PPO 决策信息”。天气、reward、观测、action mask、action grid、模型 checkpoint 均未修改。

## 5. 使用的代码、prompt 与配置

### 5.1 主运行脚本

- `src/run_183_sya_ppo_decision_point_rootcause_audit.py`
  - 复用 task 177 已审计 runtime；
  - 加载 checkpoint 1000 和 2000；
  - 对 6 个天气情景分别重放到 DAP 97 和 DAP 104；
  - 记录决策前状态、mask、PPO 确定性动作；
  - 调用 `model.policy.get_distribution(..., action_masks=...)` 读取 16 个动作的 masked probability/logit；
  - 将 checkpoint 2000 的 DAP 97/104 决策与 task 182 删除收益相连。

### 5.2 只读解释审计

- `src/audit_183_decision_point_interpretation.py`
  - 不运行 DSSAT，不调用 PPO；
  - 仅读取 task 183 完成表；
  - 生成 `near_uniform_policy_argmax_drift_to_low_value_i45` 解释标签；
  - 汇总 mask、策略集中度、checkpoint 转向、天气概率差异和 task 182 收益冲突。

### 5.3 配置与 prompt

- 配置：`configs/183_sya_ppo_decision_point_rootcause_audit.json`
- prompt：`prompts/2026-08-20_sya_ppo_decision_point_rootcause_audit.md`

### 5.4 实际执行命令

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_183_sya_ppo_decision_point_rootcause_audit.py --config configs/183_sya_ppo_decision_point_rootcause_audit.json
```

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/audit_183_decision_point_interpretation.py
```

## 6. 输入数据与模型

| 输入 | 路径或值 | 用途 | 校验状态 |
|---|---|---|---|
| PPO checkpoint 1000 | `benchmark_results/177_sya_dense_yield_credit_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt1000.zip` | 对比早期策略 | 成功加载 |
| PPO checkpoint 2000 | `benchmark_results/177_sya_dense_yield_credit_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt2000.zip` | 当前问题策略 | 成功加载 |
| 天气情景 manifest | `benchmark_results/166_sya_weather_scenario_bank_v2_fixed_format/163_sya_weather_scenario_manifest.csv` | 定义 6 个 2005 天气情景 | 已读取 |
| 物理响应 gate | `benchmark_results/167_sya_weather_v2_fixed_format_gate/164_summary.json` | 确认 DSSAT 能读取天气扰动 | passed=true |
| task 182 消融结果 | `benchmark_results/182_sya_fullseason_ppo_action_ablation/evaluation/182_ablation_effects_vs_full_ppo.csv` | 连接 DAP 97/104 删除收益 | 已读取 |

内部 scenario key `2005-2010` 只用于选择天气情景，DSSAT 物理模拟年份始终为 2005。

## 7. 实验设计与实际运行过程

对每个 checkpoint、天气情景和目标 DAP：

1. 初始化 DSSAT 环境；
2. 使用该 checkpoint 的 PPO 确定性策略从 DAP 0 重放；
3. 到达 DAP 97 或 DAP 104 的决策前状态；
4. 保存状态变量：RAIN、SWFAC、NSTRES、GRNWT、TOPWT、XLAI、累计灌溉、累计施氮；
5. 保存 action mask；
6. 保存 16 个动作的 masked probability/logit；
7. 保存 top action、selected action、legal action entropy；
8. 继续重放到收获，用于记录该 checkpoint 的动作签名。

实验规模：

- checkpoint：2 个；
- 天气情景：6 个；
- 目标 DAP：2 个；
- 决策点：24 个；
- 动作概率记录：24 × 16 = 384 条。

## 8. 失败、修正与偏差

- 主运行 completed；
- 没有训练；
- 没有修改模型、天气、reward、观测或 mask；
- 运行中出现一个 pandas `FutureWarning`，只影响未来版本 groupby 行为提示，不影响当前输出；
- task 182 的删除收益只用于解释 checkpoint 2000 的 DAP 97/104 事件，不应解释 checkpoint 1000 的动作收益。

## 9. 输出文件

| 输出路径 | 内容 | 类型 |
|---|---|---|
| `benchmark_results/183_sya_ppo_decision_point_rootcause_audit/183_rootcause_summary.json` | 主运行 QA 和初步根因标签 | 原始结果索引 |
| `benchmark_results/183_sya_ppo_decision_point_rootcause_audit/183_interpretation_addendum.json` | 最终解释 addendum | 后处理解释 |
| `benchmark_results/183_sya_ppo_decision_point_rootcause_audit/evaluation/183_decision_state_observations.csv` | 24 个关键决策点状态、mask、动作概率摘要 | 原始审计 |
| `benchmark_results/183_sya_ppo_decision_point_rootcause_audit/evaluation/183_action_mask_policy_probs.csv` | 384 条动作级 probability/logit/mask | 原始审计 |
| `benchmark_results/183_sya_ppo_decision_point_rootcause_audit/evaluation/183_observation_vector_values.csv` | 决策点 observation 向量 | 原始审计 |
| `benchmark_results/183_sya_ppo_decision_point_rootcause_audit/evaluation/183_policy_concentration_summary.csv` | 按 checkpoint 和 DAP 汇总策略集中度 | 派生审计 |
| `benchmark_results/183_sya_ppo_decision_point_rootcause_audit/evaluation/183_checkpoint_comparison.csv` | checkpoint 1000 与 2000 的动作/概率对比 | 派生审计 |
| `benchmark_results/183_sya_ppo_decision_point_rootcause_audit/evaluation/183_weather_scenario_probability_l1.csv` | 各天气情景相对 original 的概率 L1 差异 | 派生审计 |
| `benchmark_results/183_sya_ppo_decision_point_rootcause_audit/evaluation/183_replay_signature_summary.csv` | 两个 checkpoint 的全季动作签名 | 派生审计 |
| `benchmark_results/183_sya_ppo_decision_point_rootcause_audit/evaluation/183_interpretation_by_dap.csv` | DAP 97/104 的最终解释汇总 | 后处理解释 |
| `benchmark_results/183_sya_ppo_decision_point_rootcause_audit/evaluation/183_interpretation_weather_probability_summary.csv` | 天气情景概率差异解释汇总 | 后处理解释 |

## 10. 质量控制

- physical gate：通过；
- target DAP 捕获：2 checkpoint × 6 情景 × 2 DAP = 24/24；
- action probability：24 × 16 = 384/384；
- checkpoint 2000 的 DAP 97/104：no-op 和 I45/N0 全部合法；
- checkpoint 2000 mask-forced I45 行数：0；
- checkpoint 2000 选中 I45 且 no-op 合法行数：12；
- checkpoint 2000 task 182 删除事件 profit 为正的引用行数：12。

## 11. 主要结果

### 11.1 mask 没有强迫 PPO 灌水

在 checkpoint 2000 的 12 个关键决策点中：

- `I0/N0` 全部合法；
- `I45/N0` 全部合法；
- 合法动作数为 4，分别是 `I0/N0`、`I15/N0`、`I30/N0`、`I45/N0`；
- PPO 仍然 12/12 选择 `I45/N0`。

因此 DAP 97/104 的后期灌水不是 action mask 强迫出来的。

### 11.2 不是强概率坍缩，而是近乎均匀分布下的 argmax 漂移

checkpoint 2000 的 top probability 很低：

- 最小 top probability：0.264435；
- 最大 top probability：0.268141；
- legal normalized entropy：0.9967 到 0.9977；
- 对 4 个合法动作而言，完全均匀分布为 0.25，当前策略非常接近均匀。

以 original、DAP 97 为例：

| action | 管理 | 合法 | probability | rank |
|---:|---|---|---:|---:|
| 12 | I45/N0 | true | 0.268043 | 1 |
| 0 | I0/N0 | true | 0.261747 | 2 |
| 4 | I15/N0 | true | 0.260369 | 3 |
| 8 | I30/N0 | true | 0.209842 | 4 |

也就是说，PPO 不是以很强置信度认为 I45 明显最好，而是在一个近乎扁平的概率分布中，I45 以很小优势成为 deterministic argmax。

### 11.3 checkpoint 1000 到 2000 发生了系统性转向

12 个“情景 × DAP”对比中：

- checkpoint 1000 在 DAP 97/104 全部选择 `I0/N0`；
- checkpoint 2000 在 DAP 97/104 全部选择 `I45/N0`；
- 12/12 行 selected action 发生改变。

概率变化很小：

| DAP | checkpoint 1000 平均 no-op 比 I45 高 | checkpoint 2000 平均 I45 比 no-op 高 |
|---:|---:|---:|
| 97 | 0.004199 | 0.006327 |
| 104 | 0.007491 | 0.002034 |

这说明训练到 2000 时，策略不是学到了清晰强信号，而是从 no-op 轻微偏好漂移到 I45 轻微偏好。

### 11.4 天气/状态差异几乎没有改变动作概率排序

按 checkpoint 和 DAP 分组：

| checkpoint | DAP | max probability L1 vs original | mask 是否完全一致 |
|---:|---:|---:|---|
| 1000 | 97 | 0.000000 | true |
| 1000 | 104 | 0.000000 | true |
| 2000 | 97 | 0.000197 | true |
| 2000 | 104 | 0.000000 | true |

在 DAP 97/104，当日 RAIN 在 6 个情景中相同，mask 也相同。情景之间仍有 GRNWT 差异，例如 checkpoint 2000：

- DAP 97 的 GRNWT range：5.68 kg/ha；
- DAP 104 的 GRNWT range：45.41 kg/ha。

但这些残余作物状态差异没有实质改变 PPO 的动作排序。

### 11.5 与 task 182 收益结果冲突

task 182 说明：

- 删除 DAP 97 的 `I45`，6/6 情景 simple profit 上升；
- 删除 DAP 104 的 `I45`，6/6 情景 simple profit 上升；
- 12/12 个事件级引用均表明删除该灌水事件更划算。

而 checkpoint 2000 在这 12 个决策点仍全部选择 `I45/N0`。

## 12. 本次实验结论

### 12.1 可以得出的结论

本实验支持的直接根因是：

> PPO-2000 在 DAP 97/104 选择低价值 `I45/N0`，不是因为 mask 强迫，也不是因为策略已经强烈坍缩到单一动作，而是因为训练过程中形成了一个近乎均匀的策略分布，确定性 argmax 在 checkpoint 2000 系统性漂移到 `I45/N0`。

结合 task 182，这个 `I45/N0` 是低价值动作：删除它在所有事件级引用中都提高 profit/reward。

### 12.2 不能得出的结论

- 不能说 PPO 整体所有动作都无效；
- 不能说天气增强本身无效；
- 不能说更长训练一定更差；
- 不能说 reward 函数已经被证明错误；
- 不能把当前结果推广到其他站点、年份、品种或未测试 checkpoint。

### 12.3 对 PPO 决策不合理的含义

当前证据更指向：

- **排除 mask 强迫**：no-op 合法，I45 不是被规则逼出来的；
- **排除强坍缩**：top probability 只有约 0.264 到 0.268，entropy 接近均匀；
- **支持训练漂移/弱价值学习**：checkpoint 1000 选 no-op，checkpoint 2000 选 I45，但概率差只有 0.002 到 0.006；
- **支持天气/状态未被用于关键决策**：六情景概率排序几乎不变；
- **支持 reward/信用分配继续追查**：真实全季消融显示删水收益更好，但策略没有学到。

## 13. 下一步与决策 gate

建议下一步做 **reward/value 学习质量审计**，而不是直接继续加训练步数。

重点问题：

1. PPO 的 critic/value 是否把 DAP 97/104 的后续收益估错；
2. 训练 rollout 中 DAP 97/104 的动作样本是否足够，还是某些近似随机小偏差被更新放大；
3. reward 组成里水成本、daily GRNWT 增量、stress bonus 是否在这些后期动作上给出了清楚负反馈；
4. checkpoint 1000 到 2000 之间，action probability 为什么从 no-op 轻微优势漂移到 I45 轻微优势。

如果后续发现 critic/value 对 I45 的估计并不高，只是 actor argmax 近似随机漂移，则应优先考虑 checkpoint selection、stochastic evaluation、多 seed 和策略稳定性 gate。

如果发现 critic/value 明确高估 I45，则应优先追查 reward 信用分配和训练样本回报估计。

## 14. 复现命令

### 14.1 主审计

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_183_sya_ppo_decision_point_rootcause_audit.py --config configs/183_sya_ppo_decision_point_rootcause_audit.json
```

### 14.2 解释 addendum

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/audit_183_decision_point_interpretation.py
```

## 15. 权威结果顺序

1. 原始状态、mask、概率以 `183_decision_state_observations.csv` 和 `183_action_mask_policy_probs.csv` 为准；
2. checkpoint 对比以 `183_checkpoint_comparison.csv` 为准；
3. 天气情景概率差异以 `183_weather_scenario_probability_l1.csv` 为准；
4. 最终解释以 `183_interpretation_addendum.json` 和本记录为准；
5. `183_rootcause_summary.json` 的初步标签保留用于运行溯源，但最终标签以 addendum 的 `near_uniform_policy_argmax_drift_to_low_value_i45` 为准。
