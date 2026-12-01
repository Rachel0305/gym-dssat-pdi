# Task 181 corrected：SYA 后期 7/14 天局部灌溉反事实实验记录

## 1. 实验身份

- 实验编号：`181_sya_late_stage_short_horizon_counterfactual_corrected`
- 执行日期：2026-08-20
- 站点：SYA（SY）
- 作物与年份：玉米，所有情景均模拟真实源年份 2005
- PPO 来源：task 177，checkpoint 2000，seed 0
- 运行模式：只读反事实评估；没有训练 PPO
- 最终状态：completed，48/48 个候选分支完成，672 条逐日记录

## 2. 本实验想回答什么

本实验只回答下面这个局部问题：

> 在 PPO 已经推进到 DAP 96 或 DAP 111 的具体作物状态后，目标日额外灌溉 0、15、30、45 mm，是否会在未来 7 天或 14 天产生不同的籽粒增长、reward 或胁迫响应？这种局部动作价值是否随 6 个天气情景改变？

## 3. 本实验不回答什么

本实验不是以下问题的完整验证：

- 不是 PPO 整季策略是否有效的验证；
- 不是每一次 PPO 灌溉措施是否必要的整季消融；
- 不是 PPO 是否在天气扰动发生当时改变动作的验证；
- 不是整季最优灌溉量搜索；
- 不能用 14 天结果推断全生育期不需要灌溉。

若要验证 PPO 整套措施是否有效，应将完整 PPO 轨迹作为基准，分别删除 DAP 97、DAP 104 等实际 PPO 灌溉事件，并保持其他管理一致推进到收获。

## 4. 与前序实验的关系

- task 178 已回答“真实 6 个天气情景是否让 PPO 改变动作”：没有观察到实际动作变化。
- task 179 已回答“人工扫描 rain 输入是否可能触发 PPO 动作变化”：极端或人工替换的 rain 可以触发部分动作变化，但真实情景没有稳定触发。
- task 180 在 DAP 8、31、61 做一步动作 probe；这些阶段 `GRNWT` 一步增量为 0，因此 reward 只体现资源成本。
- task 181 因此把局部动作 probe 移到已有籽粒增长的后期，并把观察窗口扩展为 7/14 天。

## 5. 使用的代码、prompt 与配置

### 5.1 核心运行代码

- `src/run_181_sya_late_stage_short_horizon_counterfactual.py`
  - 包含可逐步展示的线性 `run()` 主流程；
  - 明确打印情景、目标 DAP、候选动作和分支编号；
  - 每完成一个分支即刷新 partial CSV，方便现场调试和故障恢复；
  - 负责 PPO 前缀重放、实际 action mask 检查、DSSAT 分支运行和汇总。
- `src/run_181_sya_late_stage_short_horizon_counterfactual_corrected.py`
  - corrected 薄入口；
  - 只把第二个目标日由不可比较的 DAP 110 调整为 DAP 111，并重定向输出目录；
  - 不隐藏或重写核心实验循环。
- `src/audit_181_tie_aware_interpretation.py`
  - 只读取已完成的候选结果；
  - 不运行 DSSAT，不调用 PPO；
  - 将完全相同的 GRNWT 结果表示为并列 `0=4=8=12`，避免 action index 人为打破并列。

### 5.2 配置与 prompt

- corrected 配置：`configs/181_sya_late_stage_short_horizon_counterfactual_corrected.json`
- corrected prompt：`prompts/2026-08-20_sya_late_stage_short_horizon_counterfactual_corrected.md`
- 初始失败配置：`configs/181_sya_late_stage_short_horizon_counterfactual.json`
- 初始失败 prompt：`prompts/2026-08-20_sya_late_stage_short_horizon_counterfactual.md`

### 5.3 继承的运行时代码

task 181 复用 task 177 已审计的环境契约：

- 直接当前 RAIN 观测；
- dense daily `0.158 × ΔGRNWT` yield component；
- 原 7 天动作间隔和 action mask；
- SWFAC guardrail reward 关闭；
- 水成本 `1.1 × irrigation_mm`；
- 动作空间、奖励系数和观测没有在 task 181 中修改。

## 6. 输入数据与模型

| 输入 | 路径或值 | 用途 |
|---|---|---|
| 天气情景 manifest | `benchmark_results/166_sya_weather_scenario_bank_v2_fixed_format/163_sya_weather_scenario_manifest.csv` | 定义 6 个 2005 天气情景及各自输入根目录 |
| 天气输入根目录 | `DSSAT_auto_validation/sya_weather_scenario_bank_166_fixed_format` | 提供原始及窗口降雨扰动 WTH |
| 物理响应 gate | `benchmark_results/167_sya_weather_v2_fixed_format_gate/164_summary.json` | 确认 DSSAT 会响应天气扰动；本次 gate=true |
| PPO 模型 | `benchmark_results/177_sya_dense_yield_credit_smoke2k/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt2000.zip` | 生成目标 DAP 之前的确定性管理前缀 |
| station | SYA | 单站点实验 |
| source year | 2005 | 所有伪情景仍模拟真实 2005 年，不把情景编号当物理年份 |
| seed | 0 | 固定推理种子 |

### 6.1 六个天气情景

| 内部 key | 情景 | 扰动说明 |
|---:|---|---|
| 2005 | original | 原始 2005 天气 |
| 2006 | early_dry | early 窗口降雨减少 |
| 2007 | mid_dry | mid 窗口降雨减少 |
| 2008 | late_dry | late 窗口降雨减少 |
| 2009 | early_wet | early 窗口降雨增加 |
| 2010 | mid_wet | mid 窗口降雨增加 |

这些 key 仅用于情景选择；DSSAT 物理模拟年份始终为 2005。

## 7. 实验流程

### 7.1 PPO 前序管理

每个候选分支在目标日前都重放相同的确定性 PPO 动作。保存的前序动作表显示，6 个天气情景的非零灌溉前缀相同：

- 到 DAP 96 前：DAP 0 执行 `I15 + N120`；
- 到 DAP 111 前：DAP 0 执行 `I15 + N120`，DAP 97 执行 `I45`，DAP 104 执行 `I45`。

因此本实验中的 no-op 不是“全季不灌溉”，而是目标日候选动作为 0，且目标日后的固定观察期不再投入。

### 7.2 候选动作

目标日决策前读取真实 action mask。DAP 96 和 corrected DAP 111 均允许：

| action index | 灌溉 mm | 施氮 kg/ha |
|---:|---:|---:|
| 0 | 0 | 0 |
| 4 | 15 | 0 |
| 8 | 30 | 0 |
| 12 | 45 | 0 |

### 7.3 分支时间线

对每个天气情景、每个目标 DAP、每个合法动作：

1. 重新初始化 DSSAT；
2. 重放完全相同的 PPO 前序动作；
3. 检查 DAP、RAIN、SWFAC、NSTRES、GRNWT、累计灌溉和累计施氮与参考状态一致；
4. 目标日执行一次候选动作；
5. 后续 13 天统一执行 action 0，即 `I0/N0`；
6. 同一条 14 天轨迹同时截取第 7 天和第 14 天结果。

该设计使同一情景和目标 DAP 下的 4 个分支仅在目标日灌溉量不同，用于估计一次灌溉的局部边际效果。

### 7.4 实验规模

- 6 个天气情景；
- 2 个目标 DAP；
- 每个状态 4 个合法动作；
- 共 48 个 DSSAT 分支；
- 每个分支 14 天；
- 共 672 条逐日记录；
- 每个分支在第 7 和第 14 天各产生一条候选汇总，共 96 条 candidate-horizon 记录。

## 8. 初始失败与修正

初始目标日为 DAP 96/110。运行在 original 情景 DAP 110 的预注册 mask gate 停止：

- PPO 前缀在 DAP 104 灌溉 45 mm；
- 受 7 天最小灌溉间隔限制，DAP 110 决策前只有 action 0 合法；
- 程序没有绕过 mask，也没有强制执行非法灌溉；
- 初始目录保留 4 个已完成 DAP 96 分支、partial CSV、错误栈和失败 JSON；
- corrected 运行把第二个目标日顺延到 DAP 111，满足 7 天间隔并恢复 4 个合法动作。

失败记录：`benchmark_results/181_sya_late_stage_short_horizon_counterfactual/181_failed_result.json`。

## 9. 输出文件及其含义

| 输出 | 内容 |
|---|---|
| `181_result.json` | 原始运行状态、规模、基础 diagnosis 和输出索引 |
| `181_interpretation_addendum.json` | tie-aware 权威解读；明确 GRNWT 为并列而非按 action index 排序 |
| `evaluation/181_rollout_daily.csv` | 48 个分支的 672 条逐日状态、动作和 reward 组成 |
| `evaluation/181_candidate_horizon_metrics.csv` | 每个候选动作的 7/14 天 GRNWT、reward、成本、胁迫及相对 no-op 差异 |
| `evaluation/181_scenario_action_rankings.csv` | 初始自动汇总的情景动作排序；数值可用，但 GRNWT 并列需参考 addendum |
| `evaluation/181_weather_ranking_comparison.csv` | 各天气情景相对 original 的 top action 和排序比较 |
| `evaluation/181_tie_aware_rankings.csv` | 修正并列后的 reward/GRNWT 排名 |
| `debug/181_prefix_actions.csv` | 每个情景、目标 DAP 的完整 PPO 前序动作 |
| `debug/181_progress.csv` | 48 个分支的完成进度和候选动作 |
| `debug/181_rollout_daily_partial.csv` | 每条分支结束后刷新的逐日备份，供中途调试 |
| `debug/181_horizon_partial.csv` | 每条分支结束后刷新的 7/14 天汇总备份 |

## 10. 质量控制

- physical weather-response gate：通过；
- PPO training：未执行；
- checkpoint：固定为 2000；
- reward、观测、天气、动作网格、mask：未修改；
- 所有候选动作均来自目标状态的真实 mask；
- 48 个分支全部完成；
- 所有前缀重放最大绝对误差不超过 `1e-6`；
- 所有目标状态均有 4 个预期合法动作；
- tie-aware 审计读取 96/96 条候选汇总记录。

## 11. 主要结果

### 11.1 PPO 在目标日的实际动作

6 个天气情景的 DAP 96 和 DAP 111，PPO 目标动作全部为 action 0，即 `I0/N0`。

### 11.2 天气确实改变了总体作物生长量

不同天气情景的 7/14 天 GRNWT 增量并不相同：

| 目标 DAP | horizon | 六情景 GRNWT 增量范围 kg/ha | rollout 累计降雨 mm |
|---:|---:|---:|---:|
| 96 | 7 天 | 2190.66–2230.40 | 21.1 |
| 96 | 14 天 | 4381.33–4460.79 | 67.9 |
| 111 | 7 天 | 1294.95–1325.68 | 106.2 |
| 111 | 14 天 | 3227.04–3293.46 | 133.1 |

这说明天气扰动已经造成了不同的作物生长轨迹；但是目标 DAP 后的实际降雨在 6 个情景中相同，因为天气扰动窗口已经结束。

### 11.3 额外灌溉没有改变 7/14 天 GRNWT

在全部 24 个“天气情景 × 目标 DAP × horizon”组合中：

- `I0/I15/I30/I45` 的 GRNWT 增量完全相同；
- 同一组合内最大 GRNWT spread 为 `0.0 kg/ha`；
- 相对 no-op 的最大绝对边际 GRNWT 为 `0.0 kg/ha`；
- GRNWT 的正确并列表示为 `0=4=8=12`。

### 11.4 reward 排序完全由灌溉成本决定

- 所有组合的 reward 最优动作均为 action 0；
- reward 排序均为 `0>4>8>12`；
- 水成本系数为 1.1，因此 I45 相对 I0 增加未缩放成本 `45 × 1.1 = 49.5`；
- 因为 GRNWT 增量相同，额外灌溉没有产量收益抵消成本。

### 11.5 胁迫变化

只有两条记录出现非零胁迫差异：

- early_wet，DAP 111，14 天，I45：`NSTRES +0.009175`；
- mid_wet，DAP 111，14 天，I45：`NSTRES +0.004841`。

两条记录的边际 GRNWT 仍为 0，不能解释为有利产量响应。

## 12. 本次实验结论

### 12.1 可以得出的结论

> 六个天气情景改变了作物的总体生长水平，但在 PPO 已达到的 DAP 96/111 状态、已有前序管理以及随后 7/14 天降雨条件下，目标日额外灌溉 15–45 mm 没有产生可测的边际 GRNWT 收益，也没有改变天气情景之间的局部动作排序。

PPO 在这两个目标日选择 no-op，与该局部 7/14 天 reward 比较一致。

### 12.2 不能得出的结论

- 不能说玉米整个生育期不需要灌溉；
- 不能说 PPO 的 DAP 97、DAP 104 灌溉一定无效；
- 不能说 PPO 整季策略有效或无效；
- 不能说天气增强完全没有管理价值；
- 不能用后期局部测试替代天气扰动窗口内或整季收获结果。

### 12.3 下一步针对不同问题的实验

如果问题是“PPO 已执行的措施是否有效”，下一步应做整季 PPO 动作消融：

- 完整 PPO 整季轨迹；
- 删除 DAP 97 的 I45，其他实际 PPO 动作保持一致；
- 删除 DAP 104 的 I45；
- 同时删除 DAP 97 和 DAP 104 的 I45；
- 在 6 个天气情景中推进到收获，比较最终 GRNWT、总 reward、总灌溉和胁迫。

如果问题是“天气扰动发生时是否改变动作价值”，则应在 early/mid/late 扰动窗口内设置动作分支，并继续推进到收获。两类问题必须分别报告。

## 13. 复现命令

### 13.1 corrected DSSAT rollout

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_181_sya_late_stage_short_horizon_counterfactual_corrected.py --config configs/181_sya_late_stage_short_horizon_counterfactual_corrected.json
```

### 13.2 tie-aware 只读审计

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/audit_181_tie_aware_interpretation.py
```

## 14. 权威解释顺序

1. 原始数值以 `evaluation/181_candidate_horizon_metrics.csv` 和 `evaluation/181_rollout_daily.csv` 为准；
2. 并列排名和最终文字解释以 `181_interpretation_addendum.json` 为准；
3. `181_result.json` 中较宽泛的自动 diagnosis 保留用于运行溯源，不应覆盖 tie-aware 结论。
