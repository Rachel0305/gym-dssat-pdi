# Task 177：SYA 每日籽粒增量信用分配 2K smoke

## 目的

检验任务 176 发现的“终点产量奖励稀疏”是否可能妨碍 PPO 把早期灌溉/施肥动作与后期产量变化联系起来。

## 唯一实验改变

控制版本沿用任务 174 的环境：直接观测当前 `rain`，使用原始 7 天动作间隔和其他动作安全规则，SWFAC guardrail 关闭；任务 174 已证明当前六个情景中该 guardrail 没有触发。

本任务只把产量项从终点奖励改为每日籽粒增量奖励：

```text
delta_grnwt_t = grnwt_t - grnwt_(t-1)
yield_component_t = yield_coef * delta_grnwt_t
```

其中 `yield_coef=0.158`、`reward_scale=0.001` 保持不变。资源成本、胁迫缓解奖励、天气观测、动作 grid、动作 mask、PPO 参数、seed 和六个 2005 天气情景均保持不变。

在完整 episode 且 `gamma=1` 时，逐日 `delta_grnwt` 的累加应接近最终 `grnwt`，因此本实验主要改变 reward 的时间分布和信用分配，而不是有意改变最终目标。

## 训练边界

- 总训练步数：2000；checkpoint：1000、2000。
- 只做低成本 smoke，不做 5K/10K/20K 训练。
- 不使用 2014 验证；所有物理情景仍为 2005 基准天气的六个降雨扰动版本。
- 若输出目录已存在，必须拒绝覆盖。

## 必须记录

除原有 daily 字段外，记录：

- `yield_component_mode=daily_grnwt_increment`；
- `grnwt_previous`、`grnwt_current`、`grnwt_increment`；
- `yield_component_sparse_terminal_reference`；
- `reward_sparse_reference`；
- 每个情景每日增量的均值、最大值、非零次数和负增量次数。

## 判定问题

1. 每日 `delta_grnwt` 是否真的足够大，还是大多数天接近 0；
2. 每日增量奖励是否进入 PPO 的实际 reward；
3. 1000/2000 checkpoint 的动作是否比任务 174 更有天气区分度；
4. 是否出现非零 action response、灌溉/施肥事件增加或策略坍缩减轻；
5. 如果仍然固定，说明单纯的终点信用分配不是主要原因。

## 解释边界

本任务不是为了证明 dense reward 一定更优，也不与任务 174 之外的训练结果做不公平比较。即使动作变化增加，也只能说明奖励时序可能改善了可学习性；仍需同时检查产量、资源成本、`WP_ET`、`PFP_N` 和动作结构。
