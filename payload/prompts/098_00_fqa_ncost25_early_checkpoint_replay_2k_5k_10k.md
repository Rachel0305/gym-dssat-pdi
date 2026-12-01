# 098_00 FQ early-checkpoint replay: 2K, 5K, 10K

在 `nifty_taussig` 容器中使用 `/opt/gym_dssat_pdi/bin/python`，复用 097 已训练并保存的 FQ/FQA seed=0 模型，只做只读 replay，不重新训练。

## Checkpoints

- 评估 2K、5K、10K 三个 checkpoint。
- 三个 checkpoint 均为 `nitrogen_cost=2.5`、raw observation、无天气预报、16 动作格、同一安全层和 seed=0。
- 097 的严格机制 gate 原样保留：2K 为通过候选，5K/10K 的 gate 状态不能在本任务中改写。

## Replay 与 2018 provenance

- 对每个 checkpoint 的 2014--2023 原始输入逐年 replay，必须与 097 training summary 的 endpoint 在 0.5 kg/ha 内一致。
- 对每个 checkpoint 额外 replay 隔离的 corrected 2018 天气；该 replay 不与原始天气下的 0 产量做 endpoint 等值比较，只记录输入 hash、产量和动作。
- 2018 的五情景表使用 088 corrected baseline；其他年份使用 051_02 baseline。

## 五情景

每个 checkpoint 分别生成 `null`、`recorded_farmer_template`、`dssat_auto`（DSSAT 原生自动灌溉、无外部施氮）、`official_extension_expert` 和 PPO 的 season summary、daily 表、management events 和 PPO-vs-four-baseline gaps。

## 边界

- 禁止训练、external-N、天气预报、50K/75K/100K 和新参数改动。
- 不因为某个 checkpoint 的产量更高就修改机制 gate 或直接冻结；结果用于区分“早期真实适应”与“训练噪声/后期塌缩”。
- WP_ET/PFP_N 只使用五情景 season summary 的真实输出，不从训练 summary 推断。
