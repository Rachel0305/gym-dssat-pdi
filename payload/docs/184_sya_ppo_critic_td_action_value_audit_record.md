# Task 184：SYA PPO critic / one-step TD 动作价值审计记录

> 本记录用于回答导师要求的“为什么 PPO 后期出现固定、低质量灌水策略”。  
> 注意：本实验不是重新训练，也不是完整整季收益验证；它是对 task 177 PPO 在 DAP97/104 的决策点做 actor-critic 局部一致性诊断。

## 1. 实验身份

- task ID 与名称：`184_sya_ppo_critic_td_action_value_audit`
- 日期：2026-08-20
- 站点、年份、作物：SYA；物理天气来源年仍为 2005；作物为玉米
- PPO 来源：task 177，`177_sya_dense_yield_credit_smoke2k`
- 模型/checkpoint/seed：seed 0；checkpoint 1000 和 2000
- 天气情景：
  - `original`
  - `early_dry`
  - `mid_dry`
  - `late_dry`
  - `early_wet`
  - `mid_wet`
- training 或 read-only evaluation：read-only evaluation；没有训练 PPO
- 状态：completed

## 2. 本实验想回答什么

本实验只回答一个可证伪问题：

> task 177 的 PPO 在 DAP97/104 固定选择 `I45/N0`，是因为 critic/value 也局部认为 `I45/N0` 更好，还是 actor 在近乎均匀概率下通过 deterministic argmax 漂到了 `I45/N0`？

这里的“局部认为更好”用 one-step TD proxy 表示：

```text
TD(a) = reward_scaled(s, a) + gamma * V(s')
```

也就是在同一个目标状态 `s` 下，分别执行合法候选动作 `a` 一步，然后比较即时奖励加下一状态 critic value。

## 3. 本实验不回答什么

本实验不回答以下问题：

- 不证明 PPO 整季策略是否优于 baseline；
- 不证明所有灌溉都无效；
- 不证明 DAP0 的初始施肥/灌溉是否合理；
- 不证明训练过程中的真实 advantage estimate 一定错误；
- 不测试新的 reward、observation、action grid、品种、土壤或天气增强方案；
- 不检验更长训练步数是否能修复策略。

PPO 的 critic 是 state-value `V(s)`，不是 action-value `Q(s, a)`。因此本实验构造的 `r + gamma * V(s')` 只能作为“局部 critic 一阶代理”，不能替代 task 182 的整季动作消融收益。

## 4. 与前序实验的关系

- 直接继承：
  - task 177：训练得到当前待诊断的 PPO；
  - task 182：发现删除 DAP97/104 的实际 PPO 灌水事件后，profit/reward 更好；
  - task 183：发现 DAP97/104 的 `I45/N0` 不是 action mask 强迫，也不是强概率坍缩，而是近乎均匀概率下的 deterministic argmax 漂移。
- 上一步发现：
  - checkpoint 1000 在 DAP97/104 选 no-op；
  - checkpoint 2000 在全部 6 个情景、2 个 DAP 上都选 `I45/N0`；
  - checkpoint 2000 的 top probability 只有约 0.264–0.268，策略并不“自信”；
  - no-op 合法，所以 `I45/N0` 不是 mask 强迫。
- 本次只改变：
  - 不改变环境和模型，只读取 actor policy probability 与 critic `V(s)`；
  - 在目标状态处对合法动作做一步分支，计算 one-step TD proxy。
- 保持冻结：
  - reward 函数；
  - observation；
  - action grid；
  - action mask；
  - 天气扰动数据；
  - 品种、土壤、管理文件；
  - PPO checkpoint；
  - seed。

## 5. 使用的代码、prompt 与配置

| 类型 | 路径 | 作用 |
|---|---|---|
| prompt | `prompts/2026-08-20_sya_ppo_critic_td_action_value_audit.md` | 记录本实验的目的、方法、边界和运行命令 |
| config | `configs/184_sya_ppo_critic_td_action_value_audit.json` | 声明 read-only、目标 checkpoint、目标 DAP 和情景 |
| 主脚本 | `src/run_184_sya_ppo_critic_td_action_value_audit.py` | 重放 PPO 到 DAP97/104，分支执行合法动作，计算 `reward + gamma * V(s')` |
| 后处理脚本 | `src/audit_184_critic_td_interpretation.py` | 读取 task184 结果，生成 actor-critic 解释摘要 |
| 依赖复用 | `src/run_178_sya_weather_signal_pathway_audit.py` 及其依赖链 | 复用 task 177/178 的环境 patch、weather scenario 和渲染路径 |

实际执行命令：

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_184_sya_ppo_critic_td_action_value_audit.py --config configs/184_sya_ppo_critic_td_action_value_audit.json
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/audit_184_critic_td_interpretation.py
```

## 6. 输入数据与模型

| 输入 | 路径/版本/值 | 用途 | 校验状态 |
|---|---|---|---|
| 天气 | task 177/178/168 生成并校验的 SYA 2005 六情景天气 | 构造 6 个天气情景下的目标状态 | 通过 physical gate |
| 土壤 | 继承项目 DSSAT SYA 输入 | DSSAT 模拟 | 未修改 |
| 品种 | 继承项目 DSSAT 玉米品种参数 | DSSAT 模拟 | 未修改 |
| 管理文件 | task 177/178 使用的 SYA 管理输入与渲染链 | 生成 DSSAT 环境 | 未修改 |
| PPO 模型 | `benchmark_results/177_sya_dense_yield_credit_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt1000.zip` | checkpoint 1000 actor/critic | 已存在 |
| PPO 模型 | `benchmark_results/177_sya_dense_yield_credit_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt2000.zip` | checkpoint 2000 actor/critic | 已存在 |
| manifest/split | `benchmark_results/184_sya_ppo_critic_td_action_value_audit/configs/184_scenario_split.csv` | 记录 scenario key 与情景 | 已输出 |
| physical gate | `benchmark_results/184_sya_ppo_critic_td_action_value_audit/configs/167_physical_gate.json` | 确认天气情景来源链 | 已输出 |

说明：`scenario_key` 2005–2010 是内部选择器，不是 6 个真实物理年份；这些情景的物理来源年仍是 2005。

## 7. 实验设计与实际运行过程

### 7.1 总体流程

对每个 checkpoint、每个天气情景、每个目标 DAP：

1. 载入 PPO checkpoint；
2. 按该 checkpoint 的 deterministic actor 动作，从 episode 开始重放到目标 DAP 决策前；
3. 在目标状态 `s` 记录：
   - observation；
   - action mask；
   - actor probability/logit；
   - critic value `V(s)`；
   - PPO 真实选择动作；
4. 从同一个目标状态分别执行合法候选动作一步；
5. 记录每个动作的一步结果：
   - `reward_scaled`；
   - `reward_unscaled`；
   - `yield_component_unscaled`；
   - `resource_cost_unscaled`；
   - `grnwt_increment`；
   - 下一状态 critic value `V(s')`；
6. 计算：

```text
TD(a) = reward_scaled + gamma * V(s')
```

7. 比较 PPO actor 选中的动作是否也是 TD proxy 最大的动作。

### 7.2 目标 DAP 和候选动作

- 目标 DAP：97、104；
- checkpoint：1000、2000；
- 情景数：6；
- 目标状态数：`2 checkpoints × 6 scenarios × 2 DAP = 24`；
- 候选动作 TD 行数：96；
- 目标状态合法候选动作主要为：
  - `I0/N0`
  - `I15/N0`
  - `I30/N0`
  - `I45/N0`

### 7.3 reward 与成本

沿用 task 177 的 reward：

- dense daily yield reward：`0.158 × ΔGRNWT`
- reward scale：`0.001`
- water cost：`1.1 / mm`
- N cost：`1.58 / kg`

因此，`I45/N0` 相对 `I0/N0` 的即时成本差为：

```text
45 mm × 1.1 = 49.5 unscaled reward
49.5 × 0.001 = 0.0495 scaled reward
```

如果一步内 `I45` 没有带来额外产量或下一状态价值补偿，`I45` 的 TD proxy 就会比 no-op 低约 `0.0495`。

## 8. 失败、修正与偏差

- 本次主运行未报错；
- 后处理脚本首次输出中，DAP97 的 `-0.0495` 因浮点精度在 unique 列表里重复显示；
- 已修正 `src/audit_184_critic_td_interpretation.py`，改为先四舍五入再 set 去重；
- 该修正只影响解释 JSON 的显示，不影响原始 CSV 或实验结论。

## 9. 输出文件

| 输出路径 | 内容 | 是否原始结果/派生审计 |
|---|---|---|
| `benchmark_results/184_sya_ppo_critic_td_action_value_audit/184_rootcause_summary.json` | 主脚本摘要，包含状态、样本数、rootcause 初步标签 | 原始结果摘要 |
| `benchmark_results/184_sya_ppo_critic_td_action_value_audit/evaluation/184_target_state_values.csv` | 目标状态的 observation、mask、actor probability、critic value | 原始诊断表 |
| `benchmark_results/184_sya_ppo_critic_td_action_value_audit/evaluation/184_action_one_step_td.csv` | 每个目标状态下每个合法候选动作的一步 reward、下一状态 value、TD proxy | 原始诊断表 |
| `benchmark_results/184_sya_ppo_critic_td_action_value_audit/evaluation/184_actor_critic_alignment.csv` | actor 选中动作与 TD proxy 最高动作的逐状态对照 | 原始汇总表 |
| `benchmark_results/184_sya_ppo_critic_td_action_value_audit/evaluation/184_actor_critic_group_summary.csv` | 按 checkpoint 和 DAP 聚合的 actor/TD 对齐情况 | 原始汇总表 |
| `benchmark_results/184_sya_ppo_critic_td_action_value_audit/evaluation/184_interpretation_by_checkpoint_dap.csv` | 后处理生成的 checkpoint-DAP 解释表 | 派生审计 |
| `benchmark_results/184_sya_ppo_critic_td_action_value_audit/evaluation/184_interpretation_ckpt2000_detail.csv` | checkpoint 2000 每个情景、DAP 的解释明细 | 派生审计 |
| `benchmark_results/184_sya_ppo_critic_td_action_value_audit/184_interpretation_addendum.json` | 后处理解释摘要和结论边界 | 派生审计 |
| `benchmark_results/184_sya_ppo_critic_td_action_value_audit/debug/184_progress.csv` | 运行进度记录 | 日志 |

## 10. 质量控制

- 输入 provenance：
  - 读取 task 177 的 PPO checkpoint；
  - 复用 task 178/168 的天气情景和环境 patch；
  - 输出了 scenario split 与 physical gate。
- physical gate：
  - `physical_gate_passed = true`。
- action mask 合法性：
  - 本实验只对目标状态的合法动作计算 TD；
  - DAP97/104 的核心合法动作包括 `I0/N0`、`I15/N0`、`I30/N0`、`I45/N0`。
- 前缀/状态重放误差：
  - `prefix_replay_max_abs_error = 0.0`，说明同一目标状态分支前的重放一致。
- reward 重构：
  - 输出了 scaled/unscaled reward、yield component、resource cost；
  - `I45/N0` 相对 no-op 的即时 reward 差为 `-49.5` unscaled，符合水成本。
- 样本/分支完整性：
  - target states：24；
  - candidate TD rows：96。
- 是否训练：
  - 没有训练；
  - 没有修改 PPO。
- 是否修改冻结因素：
  - 没有修改 reward、weather、observation、action mask、action grid、品种、土壤或管理文件。

## 11. 结果

### 11.1 总体结果

主结果标签：

```text
actor_i45_mostly_not_supported_by_one_step_critic_td
```

关键数值：

| checkpoint | DAP | 情景数 | actor 选 I45 | actor 选 no-op | TD 最优 no-op | TD 最优 I45 | TD 最优 I30 | actor 与 TD 对齐 | I45 相对 no-op 平均 TD 差 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 97 | 6 | 0 | 6 | 6 | 0 | 0 | 6 | -0.049500 |
| 1000 | 104 | 6 | 0 | 6 | 6 | 0 | 0 | 6 | -0.049494 |
| 2000 | 97 | 6 | 6 | 0 | 6 | 0 | 0 | 0 | -0.049500 |
| 2000 | 104 | 6 | 6 | 0 | 4 | 1 | 1 | 1 | 0.005317 |

### 11.2 checkpoint 1000

- actor 在 12/12 个目标状态都选 `I0/N0`；
- one-step TD proxy 在 12/12 个目标状态也都认为 `I0/N0` 最好；
- actor 与 TD 对齐：12/12；
- `I45/N0` 相对 no-op 的 TD 差基本为 `-0.0495` scaled reward；
- 解释：checkpoint 1000 的 actor 和 critic 局部判断一致，均不支持后期额外灌水。

### 11.3 checkpoint 2000

- actor 在 12/12 个目标状态都选 `I45/N0`；
- one-step TD proxy 的最优动作：
  - `I0/N0`：10/12；
  - `I30/N0`：1/12；
  - `I45/N0`：1/12；
- actor 与 TD 对齐：1/12；
- `I45/N0` 相对 no-op：
  - TD 差为正：2/12；
  - TD 差为负：10/12；
  - 平均即时 reward 差：`-49.5` unscaled。

解释：checkpoint 2000 的 actor 固定选 `I45/N0`，但 local critic TD proxy 大多数情况下不支持 `I45/N0`。

### 11.4 DAP97

DAP97 是最清楚的证据：

- checkpoint 2000 actor：6/6 情景都选 `I45/N0`；
- TD proxy：6/6 情景都认为 `I0/N0` 最好；
- `I45/N0` 相对 no-op 的 TD 差：`-0.0495` scaled；
- `I45/N0` 相对 no-op 的即时 reward 差：`-49.5` unscaled；
- 下一状态 critic value 没有补偿该水成本。

解释：在 DAP97，actor 的 `I45/N0` 决策不是 critic 局部价值支持出来的。

### 11.5 DAP104

DAP104 比 DAP97 更复杂：

- checkpoint 2000 actor：6/6 情景都选 `I45/N0`；
- TD proxy：
  - `I0/N0` 最好：4/6；
  - `I45/N0` 最好：1/6，出现在 `early_wet`；
  - `I30/N0` 最好：1/6，出现在 `original`；
- actor 与 TD 对齐：1/6；
- `I45/N0` 相对 no-op 的平均 TD 差为 `+0.005317` scaled，但这个均值由少数正值拉高；多数情景仍不支持 I45。

解释：DAP104 存在少数情景 critic value 对灌水后状态给出较高估值，但不足以解释 actor 在全部情景都固定选 `I45/N0`。

## 12. 本次实验结论

### 12.1 可以得出的结论

1. checkpoint 2000 的后期 `I45/N0` 固定策略，大多数情况下不是 critic one-step TD proxy 支持出来的。
2. DAP97 是最明确的问题点：actor 全选 `I45/N0`，critic TD 全部支持 no-op。
3. checkpoint 1000 仍然是 actor/critic 一致、选择 no-op；到 checkpoint 2000 后，actor 漂到 `I45/N0`，但 critic TD 大多数没有同步支持。
4. 结合 task 183，可以进一步缩小原因范围：
   - 不是 action mask 强迫；
   - 不是高概率单动作坍缩；
   - 不是 critic 局部强烈支持 `I45/N0`；
   - 更像是近乎平局概率下 actor deterministic argmax 漂移，并与 critic 局部 TD 判断不一致。

### 12.2 不能得出的结论

1. 不能说 PPO 训练时的 advantage estimate 一定错误；本实验没有直接读取训练 rollout buffer。
2. 不能说所有灌水都无效；只检查了 DAP97 和 DAP104 的目标状态。
3. 不能说 20K 训练一定不会改善；本实验没有训练更长步数。
4. 不能说天气增强无用；本实验只针对 task 177 当前 PPO 的后期固定策略做原因诊断。
5. 不能把 one-step TD 当成完整 `Q(s,a)` 或整季收益。

### 12.3 对 PPO 的含义

- PPO 是否改变动作：
  - 是。checkpoint 1000 到 2000，从 no-op 漂到 `I45/N0`。
- 动作是否具有环境收益：
  - task 182 显示删除 DAP97/104 灌水后 profit/reward 更好；
  - task 184 显示 critic one-step TD 大多数也不支持这些 I45 动作。
- PPO 整季策略是否有效：
  - 本实验不直接评价整季优劣；
  - 但它为“当前 checkpoint 2000 后期固定灌水策略质量较差”提供了机制层面的补充证据。
- 仍未验证的问题：
  - 训练过程中 advantage/return 是否噪声过大；
  - actor loss、critic loss、entropy、explained variance 是否异常；
  - checkpoint 选择是否应该从 deterministic argmax 改成带稳定性 gate；
  - 多 seed 是否重复出现类似漂移。

## 13. 下一步与决策 gate

建议下一步继续沿着“为什么 actor 会漂到低质量 I45”查训练过程，而不是立刻加长训练：

1. 审计 task 177 训练日志：
   - entropy；
   - policy loss；
   - value loss；
   - explained variance；
   - approximate KL；
   - clip fraction；
   - episode reward；
   - checkpoint 1000 到 2000 之间是否出现 value/policy 不稳定。
2. 如果训练日志不足：
   - 做一个极小成本 rerun，只增加 PPO callback 记录；
   - 不改变 reward、weather、action mask；
   - 先 2K smoke，不直接上 20K。
3. 决策 gate：
   - 如果 actor 概率长期近乎均匀，deterministic argmax 的策略不应作为“最优策略”直接报告；
   - 如果 critic loss/value 指标不稳定，应优先修复价值学习或 reward scaling；
   - 如果多 seed 出现不同固定动作，说明当前结论更像训练噪声/argmax 漂移，而不是稳健农艺策略。

## 14. 复现命令

主运行：

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_184_sya_ppo_critic_td_action_value_audit.py --config configs/184_sya_ppo_critic_td_action_value_audit.json
```

解释审计：

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/audit_184_critic_td_interpretation.py
```

快速查看关键结果：

```powershell
Get-Content -LiteralPath benchmark_results/184_sya_ppo_critic_td_action_value_audit/184_interpretation_addendum.json
Get-Content -LiteralPath benchmark_results/184_sya_ppo_critic_td_action_value_audit/evaluation/184_interpretation_by_checkpoint_dap.csv
Get-Content -LiteralPath benchmark_results/184_sya_ppo_critic_td_action_value_audit/evaluation/184_interpretation_ckpt2000_detail.csv
```

## 15. 权威结果顺序

若不同文件之间出现解释冲突，按以下顺序判断：

1. 原始逐动作表：`184_action_one_step_td.csv`
2. actor/critic 对齐表：`184_actor_critic_alignment.csv`
3. checkpoint-DAP 聚合表：`184_actor_critic_group_summary.csv`
4. 后处理解释表：`184_interpretation_by_checkpoint_dap.csv`、`184_interpretation_ckpt2000_detail.csv`
5. 后处理解释 JSON：`184_interpretation_addendum.json`
6. 本 Markdown 记录

本 Markdown 记录是解释性文档；如果与原始 CSV 数值冲突，以原始 CSV 为准。
