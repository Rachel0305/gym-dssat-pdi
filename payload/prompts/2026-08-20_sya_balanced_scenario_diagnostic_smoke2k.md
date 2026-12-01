# Task 186：SYA 平衡六情景训练与 PPO 决策过程诊断

## 实验问题

在不改变 task 177 的 reward、天气观测、动作空间和 action mask 的前提下，若把六个基于 2005 年天气的 RAIN-only 情景按固定循环均衡送入 PPO，是否还能出现后期固定 `I45/N0`？如果出现，它是否仍然是近似平局的 argmax 漂移，并且是否得到 critic/value 的支持？

## 实验范围

- 站点：SYA；玉米；一个固定品种/土壤/管理输入。
- 情景：`original`、`early_dry`、`mid_dry`、`late_dry`、`early_wet`、`mid_wet`。
- 物理模拟年份：所有情景仍为 2005；2005–2010 仅是内部情景选择键。
- 情景变化：只使用已有的 2005 年降雨扰动场景，不新生成天气，不扰动品种、播期、密度、施肥或灌溉参数。
- PPO：MaskablePPO，seed 0，2000 timesteps；checkpoint 1000/2000。
- reward：沿用 task 177 的 `0.158 * daily ΔGRNWT` 收益信用分配、资源成本、stress-relief 项和 reward scale 0.001。
- observation：沿用 task 177 的当前直接 RAIN observation。
- action mask/action grid：沿用 task 177，不修改。

## 唯一实验因素

训练 episode 的情景选择由原来的随机选择改为确定性循环：

`original → early_dry → mid_dry → late_dry → early_wet → mid_wet → original → ...`

这不是增加天气数据，也不是把 2005 伪装成六个真实年份；它只保证六个已有情景都实际进入训练。

## 训练过程日志

callback 明确记录：

- 每个 episode 的情景 key、天气情景、episode reward、episode length；
- DAP97 和 DAP104 的 pre-action state；
- 当日 legal action mask、selected action；
- legal action probability、no-op/I15/I30/I45 概率；
- policy entropy、normalized legal entropy、critic value；
- 训练 timestep 与情景覆盖。

## 解释边界

本轮只检验“情景是否均衡进入训练”和“训练过程中 actor/value 的行为”，不把 2K smoke 当作最终性能结论。若平衡采样后仍然发生固定低价值动作，才有理由进一步检查 reward credit assignment、action grid、observation 表达或训练更新强度；若行为改善，也只能说明情景覆盖是重要混杂因素，不能说明 PPO 已经在所有天气/年份上泛化。

## 运行命令

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_186_sya_balanced_scenario_diagnostic_smoke2k.py --config configs/186_sya_balanced_scenario_diagnostic_smoke2k.json --output-root benchmark_results/186_sya_balanced_scenario_diagnostic_smoke2k_retry2
```
