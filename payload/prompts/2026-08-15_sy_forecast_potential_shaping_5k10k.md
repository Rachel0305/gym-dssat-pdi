# SY 未来七天天气 potential-based shaping：2K 闸门及 5K/10K 验证

## 目的

117 实验已经证明，仅把训练从 2K 增加到 5K/10K，模型对天气替换仍没有动作响应；七天后才触发的奖励也几乎没有产生训练信号。本实验只改变奖励的时间分配方式，检验问题是否来自延迟信用分配，而不是继续盲目增加训练步数。

## 固定条件

- 站点：SYA（SY），`originIC` 输入；seed=0。
- 训练年份：2005–2013；验证年份：2014–2023。
- MaskablePPO、16 个动作、原始 046_02 observation、DSSAT native automatic irrigation；不使用 `dssat_auto_external_n`。
- 未来天气仍按每个决策日重新计算未来 7 天的三个紧凑特征：`rain_next7_norm`、`tmax_mean_next7_norm`、`dry_spell_next7_flag`。
- PPO 参数、动作安全、输入根和验证年份不变。

## 唯一干预：bounded potential-based shaping

删除 117 的七天延迟奖励，改为每一步加入：

`r_new = r_base + 0.05 × (gamma × Phi(s_next) - Phi(s_now))`

其中 `gamma=1.0`，`Phi` 只依赖当前状态与当前滚动预报：

- 天气风险 = `0.6 × rain_deficit + 0.25 × heat + 0.15 × dry_spell`；
- 作物压力 = `0.7 × swfac + 0.3 × nstres`；
- `Phi = -(0.5 + crop_stress) × weather_risk`，并限制在有限范围内。

该项不直接奖励某一个动作，只提供连续的天气条件—作物压力变化信号。每一步必须记录 `potential_before`、`potential_after` 和 `potential_shaping_reward`，以便检查该项是否实际产生训练信号。

## 分阶段执行

### Stage 1：2K smoke

只训练 2K，并保存 1K/2K。完成后做：

1. 10 个验证年份 daily 完整性、动作格和三段传输审计；
2. 未来天气列是否变化；
3. forecast-swap 和 shuffled-forecast 只读反事实审计；
4. 记录潜势差奖励的均值、绝对值、非零比例；
5. 输出逐年产量、灌溉、氮肥、PFP_N 和动作签名。

Stage 1 未通过时，严禁启动 5K/10K。

### Stage 2：5K/10K

只有 Stage 1 通过后，才在完全相同条件下运行一次 10K，并保留 2K、5K、10K checkpoint。比较训练中期和后期的：

- 产量、WP_ET、PFP_N 和水氮投入；
- 年际动作签名和 DAP1 后动作；
- forecast-swap 动作变化率；
- potential shaping reward 的实际分布。

## 预注册判定

- 基础门槛：10/10 daily、所有动作在 16-grid、请求→安全→raw→DSSAT 无错配；
- 天气响应目标：forecast-swap 动作变化率目标至少 5%，并且 DAP1 后至少 3 个验证年份发生变化；
- 性能保护：相对 117 对照，平均产量和 PFP_N 不允许下降超过 2%；
- 若动作变化仍为 0%，不能宣称模型利用了天气，停止长训练；
- 不做 25K、50K、75K 或 100K，不启动 LC，不做五情景正式 replay，除非上述门槛通过。

## 论文边界

本实验是天气信息可利用性和延迟信用分配的机制验证，不是正式性能提升结果。WP_ET 缺失时必须明确标记，不能从其他 summary 推断。
