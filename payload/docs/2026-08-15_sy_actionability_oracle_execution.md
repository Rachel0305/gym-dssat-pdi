# SY 天气 actionability oracle 执行记录

## 1. 目的

118 的 potential-based shaping 已产生连续奖励，但 forecast-swap 动作变化率仍为 0%。本轮不再训练 PPO，而是在相同参考轨迹状态下逐一尝试 16 个动作，检查未来约 7 天内动作是否真的会改变作物状态。如果动作本身没有天气相关的可利用差异，就不再继续强行调整 PPO 网络或训练步数。

## 2. 执行范围

- SYA/SY、`originIC`、seed=0；参考轨迹为 118 seed=0、2K checkpoint。
- 验证年份：2014、2018、2022；目标 DAP：约 15、45、75。
- 共 9 个决策状态、144 个候选动作；其中 72 个动作在当前安全约束下合法。
- 每个候选动作前的前缀动作完全按参考轨迹重放；候选动作后继续重放参考动作 7 个环境步。
- 只读运行：未训练、未修改天气文件、未写入正式 DSSAT 结果、未使用 `dssat_auto_external_n`。

Prompt、配置和脚本：

- `prompts/2026-08-15_sy_actionability_oracle_7d.md`
- `configs/119_00_sya_actionability_oracle_7d.json`
- `src/run_119_sy_actionability_oracle_7d.py`

## 3. 结果

| 指标 | 结果 |
|---|---:|
| 状态数 | 9 |
| 候选动作行数 | 144 |
| 合法候选动作行数 | 72 |
| 最大 7 日 `swfac` 范围 | 0 |
| 最大 7 日 `nstres` 范围 | 0.00516 |
| 最大 7 日 `topwt` 范围 | 133.42 kg/ha |
| 最大 7 日 `grnwt` 范围 | 0 |

天气风险值在 9 个状态之间约为 0.26–0.71，但以 `swfac + nstres` 最小为标准的诊断最优动作在 9 个状态中全部是不额外投入（I0/N0）。也就是说，候选灌溉/施肥动作会改变短期地上部生物量，但没有改变短期水氮胁迫或最终籽粒产量；天气风险高低也没有导致诊断最优动作发生切换。

## 4. 判定

工程输出的 `next_step_allowed=true` 只表示至少一个短期状态变量存在动作差异；它不能替代科学上的天气可行动性判断。本轮主要结论是：

1. 当前 16 动作格和 DSSAT native automatic irrigation 下，未来天气对 `swfac` 和 `grnwt` 的 7 日可利用差异很弱；
2. `topwt` 的局部差异不足以证明天气驱动的灌溉优势；
3. PPO 对天气替换保持 0% 响应是可以理解的，不能简单归因为训练不足或网络容量不足；
4. 不批准继续做 5K/10K 天气响应训练、25K/100K 长训练或 LC 类似实验。

## 5. 后续建议

如果导师仍要求继续研究“知道未来 7 天天气是否更好”，下一步应先改变实验可辨识性，而不是继续调 PPO：

- 单独构造“未来 7 天明显降雨”与“未来 7 天明显干旱”的成对情景；
- 暂时只开放灌溉动作、固定氮肥，避免水氮耦合掩盖天气效应；
- 将评价窗口扩展到完整生育阶段或全季产量，而不是只看 7 日 `topwt`；
- 先用 DSSAT/MPC 生成天气情景下的动作参考，再检验 PPO 是否能复现该动作切换。

输出文件：

- `benchmark_results/119_00_sya_actionability_oracle_7d_rerun1/119_00_summary.json`
- `benchmark_results/119_00_sya_actionability_oracle_7d_rerun1/119_00_actionability_state_summary.csv`
- `benchmark_results/119_00_sya_actionability_oracle_7d_rerun1/119_00_best_stress_actions.csv`
- `benchmark_results/119_00_sya_actionability_oracle_7d_rerun1/119_00_actionability_rows.csv`
