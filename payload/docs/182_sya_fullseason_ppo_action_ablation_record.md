# Task 182：SYA PPO 实际灌水动作全季消融记录

## 1. 实验身份

- 实验编号：`182_sya_fullseason_ppo_action_ablation`
- 执行日期：2026-08-20
- 站点：SYA（SY）
- 作物与年份：玉米，所有情景均模拟真实源年份 2005
- PPO 来源：task 177，checkpoint 2000，seed 0
- 运行模式：只读全季 evaluation；没有训练 PPO
- 最终状态：completed，24/24 个全季分支完成，3360 条逐日记录

## 2. 本实验想回答什么

本实验只回答下面这个问题：

> task 177 的 PPO-2000 在 6 个 2005 天气扰动情景中实际执行的 DAP 97 和 DAP 104 两次 `I45/N0` 灌水，对最终收获产量、总 reward、总灌溉量和水氮胁迫是否有贡献？

## 3. 本实验不回答什么

本实验不是以下问题的完整验证：

- 不是重新训练 PPO；
- 不是闭环补偿实验，即删除 DAP 97 后不让 PPO 重新选择后续动作；
- 不是判断 DAP 0 的 `I15/N120` 是否必要；
- 不是所有年份、站点、品种或所有灌溉策略的普遍结论；
- 不是天气扰动窗口内动作可行动性的验证。

## 4. 与前序实验的关系

- task 178：真实 6 个天气情景没有诱导 PPO 改变实际动作。
- task 180：早中期一步动作 probe 中，GRNWT 一步增量为 0，无法判断延迟产量效应。
- task 181：DAP 96/111 的局部 7/14 天额外灌溉没有边际 GRNWT 收益，但它没有直接检验 PPO 已经执行的 DAP 97、DAP 104 灌水是否有效。
- task 182：将问题改为全季动作消融，直接删除 PPO 实际发生的两次后期灌水，并推进到收获。

本次只改变“是否删除指定 PPO 实际灌水事件”。天气、品种、土壤、基础管理、reward、观测、action mask、action grid 和 PPO checkpoint 均保持冻结。

## 5. 使用的代码、prompt 与配置

### 5.1 主运行脚本

- `src/run_182_sya_fullseason_ppo_action_ablation.py`
  - 加载 task 177 的 PPO-2000；
  - 为每个天气情景生成完整 PPO 全季动作表；
  - 重新初始化 DSSAT，并在 4 个处理组下重放固定动作表；
  - 在消融处理里只把 DAP 97、DAP 104 的 PPO 灌水动作替换为 action 0；
  - 保存逐日记录、episode summary、相对 full PPO 的差值和 QA 表。

### 5.2 只读解释审计

- `src/audit_182_fullseason_ppo_action_ablation_interpretation.py`
  - 不运行 DSSAT，不调用 PPO；
  - 仅读取已完成的 `182_ablation_effects_vs_full_ppo.csv` 和 `182_episode_summary.csv`；
  - 加入 `5 kg/ha` 的产量实用容差，避免把 `1 kg/ha` 级别差异过度解释为有意义减产；
  - 输出 tolerance-aware 解释 JSON 和 CSV。

### 5.3 配置与 prompt

- 配置：`configs/182_sya_fullseason_ppo_action_ablation.json`
- prompt：`prompts/2026-08-20_sya_fullseason_ppo_action_ablation.md`

### 5.4 实际执行命令

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_182_sya_fullseason_ppo_action_ablation.py --config configs/182_sya_fullseason_ppo_action_ablation.json
```

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/audit_182_fullseason_ppo_action_ablation_interpretation.py
```

## 6. 输入数据与模型

| 输入 | 路径或值 | 用途 | 校验状态 |
|---|---|---|---|
| 天气情景 manifest | `benchmark_results/166_sya_weather_scenario_bank_v2_fixed_format/163_sya_weather_scenario_manifest.csv` | 定义 6 个 2005 天气情景 | 已读取 |
| 天气输入根目录 | `DSSAT_auto_validation/sya_weather_scenario_bank_166_fixed_format` | 提供 original/dry/wet WTH | 继承 task 167 gate |
| 物理响应 gate | `benchmark_results/167_sya_weather_v2_fixed_format_gate/164_summary.json` | 确认 DSSAT 能读取天气扰动 | passed=true |
| PPO 模型 | `benchmark_results/177_sya_dense_yield_credit_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt2000.zip` | 生成全季 PPO 动作表 | 存在并成功加载 |
| reward | task 177 dense daily `0.158 * ΔGRNWT` | 计算逐日 reward | 未修改 |
| action grid | `[0,15,30,45] × [0,40,80,120]` | PPO 离散动作空间 | 未修改 |
| seed | 0 | 固定推理 | 已固定 |

内部 scenario key `2005-2010` 只用于选择 6 个情景，DSSAT 物理模拟年份始终为 2005。

## 7. 实验设计与实际运行过程

### 7.1 处理组

| 处理 | 删除动作 | 目的 |
|---|---|---|
| `full_ppo` | 无 | 完整 PPO 对照 |
| `drop_dap97` | DAP 97 的 `I45/N0` 改为 action 0 | 检验 DAP 97 灌水贡献 |
| `drop_dap104` | DAP 104 的 `I45/N0` 改为 action 0 | 检验 DAP 104 灌水贡献 |
| `drop_dap97_dap104` | 两次灌水都改为 action 0 | 检验两次后期灌水的合计贡献 |

### 7.2 固定动作表

脚本先对每个天气情景完整重放 PPO-2000，生成全季动作表。6 个情景的非零动作完全相同：

`DAP0 I15/N120; DAP97 I45/N0; DAP104 I45/N0`

然后所有处理都从 DAP 0 重新运行。除指定删除事件外，后续动作继续按原 PPO 动作表执行，不重新调用 PPO 补偿。

### 7.3 实验规模

- 天气情景：6 个；
- 处理组：4 个；
- 全季分支：24 个；
- 每个分支：140 天；
- 逐日记录：3360 条；
- 删除事件：预期 24 次，实际 24 次。

## 8. 失败、修正与偏差

- 本次主运行没有失败；
- 所有分支均运行到 140 天；
- 所有实际执行动作均通过 action mask；
- 删除后后续固定动作表仍合法；
- 没有覆盖 task 177/178/181 的模型、脚本或结果；
- `182_result.json` 的自动 diagnosis 使用严格 `1e-6` 数值阈值，因此把 late_dry 中 `-1.34 kg/ha` 的极小变化也算作 raw yield loss。正式解释应参考 `182_interpretation_addendum.json` 的容差审计。

## 9. 输出文件

| 输出路径 | 内容 | 类型 |
|---|---|---|
| `benchmark_results/182_sya_fullseason_ppo_action_ablation/182_result.json` | 主运行状态、QA、自动 diagnosis、输出索引 | 原始结果索引 |
| `benchmark_results/182_sya_fullseason_ppo_action_ablation/182_interpretation_addendum.json` | 5 kg/ha 容差下的解释审计 | 后处理解释 |
| `benchmark_results/182_sya_fullseason_ppo_action_ablation/debug/182_baseline_ppo_schedule.csv` | 6 个情景的 PPO 全季动作表 | 原始动作表 |
| `benchmark_results/182_sya_fullseason_ppo_action_ablation/evaluation/182_schedule_reference_summary.csv` | baseline 动作表的全季结果摘要 | 原始摘要 |
| `benchmark_results/182_sya_fullseason_ppo_action_ablation/evaluation/182_daily_action_ablation.csv` | 24 个分支逐日状态、动作、reward 组成 | 原始逐日结果 |
| `benchmark_results/182_sya_fullseason_ppo_action_ablation/evaluation/182_episode_summary.csv` | 每个分支的最终产量、灌溉、N、reward、胁迫 | 原始汇总 |
| `benchmark_results/182_sya_fullseason_ppo_action_ablation/evaluation/182_ablation_effects_vs_full_ppo.csv` | 每个删除处理相对 full PPO 的差值 | 派生比较 |
| `benchmark_results/182_sya_fullseason_ppo_action_ablation/evaluation/182_deleted_event_check.csv` | 删除事件是否发生及替换动作 | QA |
| `benchmark_results/182_sya_fullseason_ppo_action_ablation/evaluation/182_tolerance_aware_effects.csv` | 每个消融分支的 raw/tolerance 方向分类 | 后处理解释 |
| `benchmark_results/182_sya_fullseason_ppo_action_ablation/evaluation/182_tolerance_aware_by_treatment.csv` | 按处理组汇总的容差解释 | 后处理解释 |
| `benchmark_results/182_sya_fullseason_ppo_action_ablation/debug/182_progress.csv` | 24 个分支完成状态 | QA |

## 10. 质量控制

- physical gate：通过；
- training：未执行；
- checkpoint：固定为 2000；
- 分支完整性：24/24 completed；
- 每个分支长度：140 天；
- action legality：所有实际执行动作合法；
- DAP schedule：所有分支 DAP 与固定动作表匹配；
- 删除事件：预期 24 次，实际 24 次；
- 删除后灌溉量变化：单次删除节水 45 mm；两次删除节水 90 mm；
- 施氮量：所有处理均为 120 kg/ha，仅保留 DAP 0 `N120`。

## 11. 结果

### 11.1 full PPO 对照

6 个天气情景的 full PPO 动作完全相同，均为：

`DAP0 I15/N120; DAP97 I45/N0; DAP104 I45/N0`

| 天气情景 | full PPO final GRNWT kg/ha | 灌溉 mm | N kg/ha |
|---|---:|---:|---:|
| original | 9590.06 | 105 | 120 |
| early_dry | 9688.54 | 105 | 120 |
| mid_dry | 9662.00 | 105 | 120 |
| late_dry | 9789.86 | 105 | 120 |
| early_wet | 9509.90 | 105 | 120 |
| mid_wet | 9473.54 | 105 | 120 |

### 11.2 相对 full PPO 的消融效应

| 处理 | 平均 ΔGRNWT kg/ha | ΔGRNWT 范围 kg/ha | 平均 Δsimple profit | 平均 Δunscaled reward | 节水 |
|---|---:|---:|---:|---:|---:|
| drop_dap97 | +22.09 | +1.69 到 +38.52 | +71.59 | +52.99 | 45 mm |
| drop_dap104 | +9.45 | -1.34 到 +20.22 | +58.95 | +50.99 | 45 mm |
| drop_dap97_dap104 | +25.66 | -0.49 到 +48.73 | +124.66 | +103.05 | 90 mm |

严格 raw 数值下：

- 18 个非 full PPO 分支中，16 个最终产量高于 full PPO；
- 2 个最终产量略低于 full PPO，均出现在 late_dry，最大降幅仅 `1.34 kg/ha`；
- 18/18 个分支 simple profit 均高于 full PPO；
- 18/18 个分支 unscaled reward 均高于 full PPO。

按 `5 kg/ha` 实用容差：

- 15 个分支为有意义增产；
- 3 个分支为近似无变化；
- 0 个分支出现有意义减产。

### 11.3 胁迫结果

删除 DAP 97 或 DAP 104 后，最大 `NSTRES` 多数下降。唯一 raw 增加为 late_dry 的 `drop_dap104`，`max NSTRES` 只增加 `0.0024`，没有对应的有意义产量优势。

## 12. 本次实验结论

### 12.1 可以得出的结论

在 task 177 PPO-2000、SYA、2005 六个天气扰动情景、固定后续 PPO 动作表条件下，DAP 97 和 DAP 104 两次实际 PPO 灌水没有表现出必要的正贡献。

更具体地说：

- 删除这两次灌水通常不减产，反而多数情景略微增产；
- 即使严格 raw 数值出现极小减产，幅度也只有 `1.34 kg/ha`，按 `5 kg/ha` 容差不构成有意义减产；
- 删除灌水在所有非 full PPO 分支中都提高 simple profit 和 unscaled reward；
- 因此 full PPO 的 DAP 97、DAP 104 灌水更像是固定策略中的低价值或负价值动作，而不是被本实验支持的有效适应性管理。

### 12.2 不能得出的结论

- 不能说“全季都不需要灌溉”，因为 DAP 0 的 `I15/N120` 没有被消融；
- 不能说 PPO 闭环策略一定无效，因为本实验没有允许 PPO 在删除后重新补偿；
- 不能说其他年份、站点、品种也相同；
- 不能说天气扰动没有管理价值，只能说该 PPO checkpoint 没有把 DAP 97/104 这两次灌水转化为有效收益。

### 12.3 对 PPO 坍缩/固定策略诊断的含义

这个结果支持一个更具体的判断：

> PPO-2000 后期固定执行 `DAP97 I45` 和 `DAP104 I45`，并不是因为这两次动作在全季收获结果上有清楚优势；相反，删除它们后 reward/profit 更好，产量也没有实质损失。

这说明后续追查应重点放在 PPO 为什么学到并保留这种固定动作模板，例如 delayed reward 信用分配、动作成本权衡、训练步数下的策略早熟、动作 mask 与状态分布共同造成的局部固定策略。

## 13. 下一步与决策 gate

建议下一步不要直接加训练步数，而是做两个更针对性的诊断之一：

1. **闭环补偿消融**：删除 DAP 97 后，从 DAP 98 起重新让 PPO 根据新状态决策到收获，检查 PPO 是否会补灌，以及补灌是否有效。
2. **DAP 97/104 决策点 policy-logit/action-value 审计**：固定真实状态，读取 action mask、候选动作、policy probability 或动作选择边界，检查 PPO 为什么偏向 `I45/N0`。

如果闭环补偿仍然选择无效灌水，或 action-value 审计显示资源成本没有被策略有效利用，则应优先调整 reward/信用分配或训练选择 gate，而不是继续盲目拉长训练。

## 14. 复现命令

### 14.1 主实验

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_182_sya_fullseason_ppo_action_ablation.py --config configs/182_sya_fullseason_ppo_action_ablation.json
```

### 14.2 只读解释审计

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/audit_182_fullseason_ppo_action_ablation_interpretation.py
```

## 15. 权威结果顺序

1. 原始数值以 `182_daily_action_ablation.csv`、`182_episode_summary.csv` 和 `182_ablation_effects_vs_full_ppo.csv` 为准；
2. 删除事件与动作合法性以 `182_deleted_event_check.csv` 和 `182_progress.csv` 为准；
3. 容差解释以 `182_interpretation_addendum.json`、`182_tolerance_aware_effects.csv` 和本记录为准；
4. `182_result.json` 中自动 diagnosis 保留用于运行溯源，但其严格阈值解释不应覆盖 tolerance-aware 结论。
