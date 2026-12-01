# 128：SY forecast resource cost 0.5 倍 2K smoke

## 实验设计

本轮只改变 reward 中的资源成本系数：

- `water_cost: 1.10 → 0.55`；
- `nitrogen_cost: 1.58 → 0.79`。

SYA/SY、originIC、seed=0、rolling 7-day forecast、28 个天气特征、16 格动作、PPO linked-management 和安全规则均保持不变。DSSAT 原生自动灌溉、`dssat_auto_external_n`、5K/10K/100K 均未启用。

## 闸门

- 容器 dry-run 通过，并核验有效 reward 参数为 water=0.55、nitrogen=0.79。
- 2K 完成；10/10 验证年份 daily 文件齐全，动作网格、forecast 列和传输闸门均通过。
- raw→safe mismatch=0，mask forced noop=0，safety trigger=0。

## 与 111 forecast 2K 基线比较

| 指标 | 原 forecast 2K | resource cost=0.5 | 差值 |
|---|---:|---:|---:|
| 平均产量 kg/ha | 9752.3 | 9339.8 | -412.5 |
| 平均灌溉 mm | 124.5 | 118.5 | -6.0 |
| 平均 PFP_N | 40.63 | 38.92 | -1.72 |
| 动作熵 bit | 0.385 | 0.451 | +0.066 |
| 非零动作比例 | 4.92% | 6.08% | +1.16 个百分点 |

动作多样性有轻微改善，但产量和 PFP_N 变差；因此不能把熵增加解释为性能改善。

## SY 2017

resource cost=0.5 的 2017 产量为 6277.9 kg/ha、灌溉 105 mm、PFP_N 26.16；原 forecast 2K 为 9016.7 kg/ha、135 mm、PFP_N 37.57。单年结果明显变差。

## 判定

降低资源成本惩罚确实让动作略微不那么集中，但没有解决“天气信号转化为有效管理”的问题，反而降低了产量。因此不批准继续用这个 0.5 倍 reward 跑 5K/10K，也不批准冻结该版本。

下一步不再盲目调 resource cost；如果继续，应改为检查 delayed yield credit 或 stress-relief 项的尺度，并且每次只改一个 reward 项、先做 2K smoke。
