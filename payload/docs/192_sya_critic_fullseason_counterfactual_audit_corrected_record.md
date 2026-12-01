# Task192：critic—整季收益反事实审计（N/profit校正记录）

## 结论

TD与真实剩余profit在多数状态不一致，且50K/100K有共同误判；支持critic/时间信用问题。

## 为什么需要校正

retry1的180条DSSAT轨迹均完成，但原导出错误地从`safety_state.cumulative_nitrogen`读取N；实际运行时N累计量位于`last_action_info.season_cumulative_n`。原始raw profit因此为NaN，不能用于排序。

本校正不运行DSSAT、不重新训练PPO：从每条已保存的安全动作序列解析实际N，重新计算remaining/full-season raw profit和PFP_N。原始retry1输出保留未改。

本文件是 Task192 的**可引用校正记录**；不要使用 retry1 根目录中未校正的 `192_result.json` 和未校正分支表中的 raw profit 字段。

## 实验设计与Task189的区别

- 模型：冻结 Task191 的 50K 与100K checkpoint；50K已在Task191中与Task190的50K严格复现。
- 天气：2005派生的 original、early_dry、mid_dry、late_dry、early_wet、mid_wet 六情景。
- 目标状态：每个 checkpoint × 情景 × DAP2/31/61/91，共48个。
- 分支：目标日前严格重放该 checkpoint 的确定性 PPO 历史；目标日分别尝试合法 I0/I15/I30/I45（均N0）；目标日后继续由同一个冻结 PPO 确定性控制至收获。
- Task189只执行候选动作一步，并以 `reward + gamma×V(next)` 为局部代理；Task192将候选动作后的PPO闭环运行到收获，因此可用真实剩余profit检验该代理。

## reward、raw profit与排序定义

- `remaining_reward_return_scaled`：目标日（含）至收获的环境 reward 累加。
- `remaining_profit_simple_corrected`：`(final_GRNWT - target-day GRNWT) - 1.1×后续灌溉 - 1.58×后续N`。
- `one_step_td_scaled`：`target_reward + gamma×V(next)`；它是 critic 的局部动作代理，不是模型直接输出的Q值。
- 每个状态只在实际合法的候选动作之间排名；DAP2 的 I45/N0 均被mask判为不合法，不能解释为 PPO 自由放弃该动作。

## 关键结果分层

| checkpoint | DAP | TD top=真实profit top | actor=真实profit top | 真实最佳动作（六情景汇总） | actor动作（六情景） |
|---:|---:|---:|---:|---|---|
| 50K | 2 | 3/6 | 3/6 | I0:3，I30:3 | I30:6 |
| 50K | 31 | 0/6 | 0/6 | I45:6 | I30:6 |
| 50K | 61 | 6/6 | 0/6 | I0:6 | I15:6 |
| 50K | 91 | 0/6 | 6/6 | I15:6 | I15:6 |
| 100K | 2 | 1/6 | 1/6 | I0:1，I30:5 | I0:6 |
| 100K | 31 | 1/6 | 0/6 | I45:6 | I30:6 |
| 100K | 61 | 6/6 | 0/6 | I0:6 | I15:6 |
| 100K | 91 | 0/6 | 6/6 | I15:6 | I15:6 |

由此可见，DAP2 的真实最佳动作会随天气改变，而同一checkpoint的actor动作保持不变；DAP31 的真实最佳为 I45，而50K/100K actor均为 I30。该现象与Task191的低天气响应、固定动作序列相一致。

## 对原因的解释

已验证事实：

- 在48个状态中，TD top 与真实profit top一致17/48（35.4%）；50K与100K共同误判13个状态。
- actor 与真实profit top一致16/48（33.3%）。
- reward return top 与真实profit top一致48/48（100%）。因此本轮不支持“reward的目标方向与raw profit相反”。
- 180条合法候选DSSAT分支均成功到收获；12条未执行是DAP2的I45/N0受mask限制，并非DSSAT失败。

最强解释：critic使用的局部 TD 代理没有正确代表候选动作后当前PPO闭环策略所产生的长期后果，支持 critic 校准/时间信用分配问题。actor也存在策略失配，尤其没有随DAP2天气差异改变动作；但本轮不能仅凭此区分是actor更新、熵衰减、观测利用不足还是两者共同造成。

未解决问题：本轮只比较四个N=0候选动作，且候选动作后仍跟随当前PPO；因此不能把某个候选动作称作重新优化后的全季全局最优策略，也不能据此声称定位到具体代码bug。

## 代码、配置、命令和失败修正

- 主反事实脚本：`src/run_192_sya_critic_fullseason_counterfactual_audit.py`。
- 运行配置：`configs/192_sya_critic_fullseason_counterfactual_audit_retry1.json`。
- 只读校正脚本：`src/finalize_192_counterfactual_n_profit_correction.py`。
- 主运行命令：

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_192_sya_critic_fullseason_counterfactual_audit.py --config configs/192_sya_critic_fullseason_counterfactual_audit_retry1.json
```

- 校正命令（不运行PPO或DSSAT）：

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/finalize_192_counterfactual_n_profit_correction.py
```

初次运行的192条分支在候选动作前因前缀字段名错误而停止，原始部分CSV被保留。retry1修正后重新运行这些失败支路；随后发现N累计字段初始导出为空，使用保存的安全动作序列作只读校正。两次问题及其修正均未改变reward、observation、action、mask、天气、checkpoint或训练过程。

## 完整性

- 目标状态：48；候选记录：192。
- DSSAT实际成功：180；候选动作因mask不合法而未执行：12（均为DAP2的I45/N0）；DSSAT运行错误：0。
- TD top—真实profit top：35.4%；actor—真实profit top：33.3%。
- 50K与100K共有TD误判状态：13。

## 证据边界

候选动作后仍由当前冻结PPO继续控制，因此这衡量的是当前策略闭环下的局部长期后果，不是重新优化后的全局最优控制。

## 文件

- 校正结果：`benchmark_results/192_sya_critic_fullseason_counterfactual_audit_retry1/correction/192_result_n_profit_correction.json`
- 分支表：`benchmark_results/192_sya_critic_fullseason_counterfactual_audit_retry1/correction/192_fullseason_counterfactual_n_profit_corrected.csv`
- critic校准表：`benchmark_results/192_sya_critic_fullseason_counterfactual_audit_retry1/correction/192_critic_calibration_summary_corrected.csv`
- actor对照表：`benchmark_results/192_sya_critic_fullseason_counterfactual_audit_retry1/correction/192_actor_vs_true_best_action_corrected.csv`
