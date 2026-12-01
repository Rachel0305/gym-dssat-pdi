# Task 192：SYA PPO critic 与整季收益的反事实校准审计

## 给 Terra 的执行任务

请在当前项目中完成并运行一轮“冻结 PPO、反事实运行到收获”的诊断实验，用来判断 Task190/Task191 中 critic 是否错误评价了早期灌溉的长期后果。

本轮不训练 PPO，不修改 reward、观测、动作空间、天气情景或 action mask。只读取已有的 50K 和 100K checkpoint，在固定历史状态上分别测试候选动作，并让每个候选动作继续运行到收获。

## 1. 要回答的问题

Task191 已经表明：2K 到 100K 后，PPO 仍然在早期快速使用灌溉额度，约 DAP93 用完240 mm，后期只剩 no-op。

Task189 只做过一步 TD 代理审计，不能说明动作到收获时的实际收益。因此本轮要回答：

> critic 认为早期灌溉有价值时，这个判断是否真的对应更高的剩余整季 profit？如果不对应，是否存在 critic 价值高估或长期时间信用分配问题？

## 2. 输入和冻结条件

### PPO checkpoint

只使用以下已有模型，不重新训练：

- Task190 50K checkpoint；
- Task191 100K checkpoint。

如果 Task191 的 50K checkpoint 已经与 Task190 50K 严格复现，可以任选其一，但必须在记录中写明实际路径和选择理由。优先使用 Task191 目录中已经验证过的 checkpoint，避免混用未经核对的模型。

### 天气与情景

沿用 Task190/191 的六个 2005 年派生天气情景和固定轮换：

- original
- early_dry
- mid_dry
- late_dry
- early_wet
- mid_wet

不新增年份，不重新生成天气，不改变天气扰动。

### 目标日

每个 checkpoint、每个天气情景测试：

`DAP2、DAP31、DAP61、DAP91`

### 候选动作

在目标日读取真实 action mask。对目标日所有合法候选动作做分支，重点包括：

- no-op / I0-N0；
- I15-N0；
- I30-N0；
- I45-N0。

如果某个动作在目标日不合法，不能强行执行，记录 `legal=false` 和 mask 原因。候选动作只改变目标日；目标日前的 PPO 历史动作必须保持不变。

## 3. 反事实运行方式

对每一个“checkpoint × 天气情景 × 目标DAP”状态：

1. 从播种开始，按照该 checkpoint 的 PPO 原始策略运行到目标日之前；
2. 保存目标日的观测、actor 动作概率、critic 的 `V(s)`、累积灌溉/施肥量和 action mask；
3. 在目标日分别替换为每一个合法候选动作；
4. 从目标日之后继续使用同一个冻结 PPO checkpoint 选择动作，直到收获；
5. 对每个分支记录真实的剩余整季结果。

注意：

- 目标日前不能使用候选动作分支；
- 候选动作之后的后续动作必须由同一个冻结 PPO 决定，不能人工固定成 no-op；
- 不要把“目标日之后 no-op”的旧测试逻辑混入本轮；
- 每个 DSSAT 分支必须使用独立临时输入/输出，不能污染其他分支；
- 原始 PPO 轨迹和每个反事实分支都要保留足够的 provenance 字段。

优先阅读和复用：

- `src/run_189_sya_gap1_early_irrigation_reward_critic_audit.py`
- `src/run_184_sya_ppo_critic_td_action_value_audit.py`
- `src/run_191_sya_balanced_irrigation_gap1_100k_learning_curve.py`

不要重写 DSSAT 环境；只在现有 replay/branch 方法上增加“持续到收获”的结果记录。如果现有代码的执行语义无法满足上述方式，先在记录中说明限制，不要悄悄替换成另一种测试。

## 4. 必须记录的指标

### 目标状态层面

- checkpoint_step；
- scenario_key/weather_variant；
- target_dap；
- 目标日前历史累计 irrigation/N；
- 目标日 action mask 及合法动作数；
- actor 每个动作的概率和 actor 选中的动作；
- critic `V(s)`；
- 目标日观测关键字段，至少保留可追溯的原始 observation 或其哈希/路径。

### 候选动作分支层面

对每个合法候选动作记录：

- candidate_action；
- 目标日即时 reward scaled/unscaled；
- 目标日之后到收获的累计 reward return；
- 真实剩余整季 profit；
- 最终 final_grnwt；
- 最终 total irrigation、total N 和 PFP_N；
- 首次达到240 mm的 DAP；
- 后续实际 action sequence；
- 是否 DAP97/104 只剩 no-op；
- DSSAT 运行是否成功。

如果当前 reward 不是 profit 本身，必须同时报告 reward return 和 raw profit，不能把两者混为同一个指标。

## 5. 必须生成的比较结果

至少生成以下文件：

- `evaluation/192_target_state_values.csv`：目标状态的 actor、critic、mask；
- `evaluation/192_fullseason_counterfactual.csv`：每个目标日候选动作运行到收获的结果；
- `evaluation/192_critic_calibration_summary.csv`：critic/TD排序与真实剩余 profit 排序的对比；
- `evaluation/192_actor_vs_true_best_action.csv`：actor 选中动作、critic认为的动作、真实整季最优动作三者对照；
- `192_result.json`：运行状态、输入路径、模型路径、样本数量、成功/失败计数和结论标签。

比较至少包括：

- critic top action 是否等于真实剩余 profit top action；
- actor selected action 是否等于真实剩余 profit top action；
- `V(s)` 或 one-step TD 与真实剩余整季 profit 的排序一致率；
- critic 对早期灌溉分支的高估/低估方向；
- 50K 与 100K 是否存在相同误判；
- 不同天气情景下真实最优动作是否改变，而 actor 是否仍固定。

## 6. 结果解释规则

### 支持 critic/时间信用问题

如果在多个情景和目标日中：

- critic/TD 认为 I15/I30/I45 比 no-op 好；
- 但反事实运行到收获后，no-op 的真实剩余 profit 更高；
- 并且这种误判在50K和100K都存在。

此时可以说 critic 的长期价值估计与真实整季结果不一致，支持时间信用分配或 critic 校准问题，但不能直接声称已经证明具体代码 bug。

### 支持 reward/目标定义问题

如果 critic 的排序与实际 reward return 一致，但 reward return 与 raw profit 排序不一致，则重点检查 reward 的成本、产量和资源项权重，而不是先归因于 critic。

### 支持 actor/策略问题

如果真实剩余 profit 的最优动作随天气或状态改变，但 actor 在多个状态仍输出同一动作，而 critic 也没有稳定解释该动作，则重点检查 actor 学习、观测使用和策略熵/坍缩。

### 支持 action mask 问题

如果真实最优动作在目标日根本不合法，必须报告 mask 约束；不能把它写成 PPO 主动选择错误。

### 证据边界

本轮是冻结策略下的局部反事实审计，不等于重新优化整季最优策略。候选动作之后仍跟随当前 PPO，因此结论只能描述当前策略的长期动作后果，不能声称得到全局最优控制策略。

## 7. 文件保护、运行和资源限制

建议新建：

- `src/run_192_sya_critic_fullseason_counterfactual_audit.py`
- `configs/192_sya_critic_fullseason_counterfactual_audit.json`
- `docs/192_sya_critic_fullseason_counterfactual_audit_record.md`
- `benchmark_results/192_sya_critic_fullseason_counterfactual_audit/`

如果输出目录已存在，停止并报告，不要覆盖。不得修改已有 reward、环境、checkpoint 或 Task189/190/191 输出。

运行前先做语法检查和配置检查。使用 Docker 解释器：

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python -m py_compile src/run_192_sya_critic_fullseason_counterfactual_audit.py
```

实际运行命令建议为：

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_192_sya_critic_fullseason_counterfactual_audit.py --config configs/192_sya_critic_fullseason_counterfactual_audit.json
```

本轮不训练 PPO。若 DSSAT 分支运行失败：

- 保留已完成的 CSV、日志和进度文件；
- 记录失败发生的 checkpoint、情景、DAP 和候选动作；
- 不要盲目重复所有分支；
- 先修正代码后只重跑失败分支，并在记录中写清楚。

## 8. 实验记录要求

`docs/192_sya_critic_fullseason_counterfactual_audit_record.md` 必须写清楚：

1. 实验目的；
2. 与 Task189 的区别；
3. 使用的 checkpoint、天气、DAP、候选动作；
4. 目标日前历史动作如何生成；
5. 目标日动作如何替换；
6. 目标日后如何继续由 PPO 控制到收获；
7. reward return 与 raw profit 的定义；
8. 使用的代码、config、输入和实际命令；
9. 分支成功/失败数量；
10. critic、actor 和真实整季最优动作的比较；
11. 已验证事实、可能解释、未解决问题；
12. 下一步是否需要修改 reward、critic 训练、observation 或 mask。

## 9. Terra 完成后的回报格式

请回报：

- 实际创建/修改的文件；
- 实际运行命令；
- 目标状态数和反事实分支数；
- DSSAT 成功/失败数；
- critic top 与真实 profit top 的一致率；
- actor top 与真实 profit top 的一致率；
- 50K 与100K是否出现相同误判；
- 最终支持哪一种主要解释；
- 结论边界和下一步建议。
