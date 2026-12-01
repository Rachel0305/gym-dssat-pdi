# SY 未来七天天气 potential-based shaping 执行记录

## 1. 实验目的

117 的 5K/10K 结果表明，单纯增加训练步数不能让 PPO 对未来天气产生动作响应，而且七天延迟奖励几乎没有触发。本轮只改变奖励的时间分配方式：删除稀疏的七天延迟奖励，加入一个有界的、每步计算的 forecast-conditioned potential difference。天气观测、PPO、动作格、DSSAT native automatic irrigation、输入根和年份均保持不变。

## 2. Prompt、配置和 runner

- Prompt：`prompts/2026-08-15_sy_forecast_potential_shaping_5k10k.md`
- 配置：`configs/118_00_sya_originIC_forecast_potential_shaping_5k10k.json`
- Runner：`src/run_118_sy_forecast_potential_shaping_5k10k.py`
- 反事实审计：`src/audit_118_sy_forecast_potential_counterfactual.py`

实际训练输出：

`benchmark_results/118_00_sya_originIC_forecast_potential_shaping_smoke2k_rerun1`

## 3. 执行条件

- SYA/SY、`originIC`、seed=0；训练年份 2005–2013，验证年份 2014–2023。
- MaskablePPO、16 个动作：灌溉 0/15/30/45 mm × 氮肥 0/40/80/120 kg/ha。
- 每个决策日重新计算未来 7 天三个紧凑天气特征。
- Potential：

`Phi = -(0.5 + 0.7*swfac + 0.3*nstres) * (0.6*rain_deficit + 0.25*heat + 0.15*dry_spell)`

加入的奖励为 `0.05 × (gamma*Phi_next - Phi_now)`，其中 `gamma=1.0`。该项不直接指定动作，只提供连续的天气—作物压力信号。

## 4. Stage 1：2K smoke 结果

2K 训练、验证和基础传输审计均通过：10/10 daily 文件完整，动作全部在 16-grid 内，请求→安全动作→raw→DSSAT 无错配，未来天气列存在且随季节变化。

| checkpoint | 平均产量 (kg/ha) | 平均灌溉 (mm) | 平均氮肥 (kg/ha) | 平均 PFP_N | 跨年动作序列数 |
|---:|---:|---:|---:|---:|---:|
| 1K | 9979.86 | 240 | 240 | 41.583 | 3 |
| 2K | 10021.86 | 240 | 240 | 41.758 | 1 |

潜势奖励确实产生了连续信号：10 个验证年份共 1381 个决策状态，非零 shaping reward 1318 条（95.4%），总和约 0.20387。因此，本轮不是“奖励没有生效”。

## 5. 天气反事实审计

对 2K checkpoint 收集了 1381 个验证决策状态，只替换未来天气向量，再重新预测动作；没有把反事实动作写回 DSSAT。

| checkpoint | 决策状态数 | 跨年天气替换动作变化率 | 打乱天气动作变化率 | DAP1 后变化 | 变体动作是否合法 |
|---:|---:|---:|---:|---:|:---:|
| 2K | 1381 | 0% | 0% | 0 | 是 |

审计结果：`benchmark_results/118_00_sya_originIC_forecast_potential_shaping_smoke2k_rerun1/audits/118_00_counterfactual/summary.json`

## 6. 判定

Stage 1 的基础工程闸门通过，但“天气响应闸门”失败。尽管 potential shaping 已经产生了连续且高覆盖率的奖励信号，PPO 仍然完全不改变天气替换后的动作。因此，当前问题不再主要是七天延迟信用分配，而更可能是：

1. 当前动作格和 DSSAT 自动灌溉下，未来天气对动作的实际可利用价值很低；或
2. MLP policy 在训练中仍然忽略附加天气特征；或
3. 当前 potential 只改变了奖励数值，没有把天气差异转化为可区分的动作价值。

按预注册规则，本轮不启动 5K/10K，不做 25K/100K，不启动 LC，也不做正式五情景 replay。下一步应先做少量 DSSAT actionability oracle：在同一决策状态下比较干旱/高温与降雨天气下 16 个动作的 7 天风险和产量差异，确认天气是否真的会改变合理动作；不能继续靠增加训练步数强行推动策略响应。
