# 177 SYA daily grain-growth credit assignment smoke

- Control environment: task 174 direct-rain observation, original 7-day action mask, SWFAC guardrail disabled.
- Only reward change: terminal yield component replaced by daily `0.158 * (GRNWT_t - GRNWT_(t-1))`.
- Reward scale, resource costs, stress-relief coefficients, weather scenarios, PPO settings and seed unchanged.
- Training status: `completed`; action response passed: `False`.
- Result: `benchmark_results/177_sya_dense_yield_credit_smoke2k/177_result.json`.

## 结果补充

- 12 个 daily episode 文件均完成输出；物理 gate 通过。
- `grnwt_increment` 非零共 432 行，即每个 episode 36 行，集中在 DAP96–131；并不是整个生育期每天都有产量增量。
- 非零增量的跨文件平均约为 `266.6 kg/ha`，对应的未缩放 `yield_component` 平均约为 `42.1`；因此“乘以 0.158 后完全没有变化”的直觉不适用于本次 DSSAT 输出。
- 所有 episode 中每日 `yield_component` 的累加都等于 `0.158 × 最终 GRNWT`，最大绝对误差约为 `4.5e-13`；因此本实验改变的是奖励时序，没有明显改变完整 episode 的产量目标。
- 2K smoke 的 `action_response_passed=False`：六个天气情景在 checkpoint 1000/2000 的 post-DAP1 action change rate 均为 0。
- 这说明把终点产量奖励前移到 DAP96–131 的每日增量，至少在当前 2K 训练中没有诱导 PPO 对降雨情景产生不同管理行为。
