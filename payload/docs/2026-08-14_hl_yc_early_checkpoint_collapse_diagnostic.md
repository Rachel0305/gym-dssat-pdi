# HL/YC early-checkpoint collapse diagnostic（2026-08-14）

## 诊断问题和口径

本次只读取已有 2K smoke 的 daily CSV，不训练、不加载 PPO 模型、不启动
DSSAT。比较 HL/YC 的 seed0 和真实 seed1，在 1K 与 2K checkpoint 的：

- 跨年份 action signature；
- 正动作数量、DAP1 后动作数量和正动作熵；
- 产量、灌溉和施氮；
- seed0 与 seed1 的逐年差异。

这里同时保留两种 signature：严格 gate 使用的“正动作组合集合”，以及本次
诊断使用的“带 DAP 和动作的完整事件序列”。后者更细，不能替代预注册 gate。

## 主要发现

### HL：存在中等程度的晚期策略收缩，但不是完全塌缩

| case | checkpoint | 完整事件 signature 数 | 平均正动作 | 正动作熵 | 平均产量 | 灌溉 |
|---|---:|---:|---:|---:|---:|---:|
| seed0 | 1K | 9 | 8.1 | 1.64 | 6836.3 | 198.0 |
| seed0 | 2K | 2 | 6.0 | 2.09 | 6746.9 | 135.0 |
| seed1 | 1K | 9 | 13.0 | 1.15 | 6836.7 | 240.0 |
| seed1 | 2K | 6 | 11.2 | 1.46 | 6802.2 | 240.0 |

HL 两个 seed 都从 1K 到 2K 出现年份 signature 减少。seed1 的产量只下降约
34.5 kg/ha，灌溉不下降，正动作熵反而上升。因此 HL 更像是动作组合层面的
跨年份收缩，而不是训练后期造成的全面性能崩溃。

### YC：seed1 没有明显的后期产量塌缩，但跨 seed 差异明显

| case | checkpoint | 完整事件 signature 数 | 平均正动作 | 正动作熵 | 平均产量 | 灌溉 |
|---|---:|---:|---:|---:|---:|---:|
| seed0 | 1K | 3 | 2.0 | 1.00 | 6430.8 | 61.5 |
| seed0 | 2K | 9 | 7.6 | 1.10 | 7969.5 | 144.0 |
| seed1 | 1K | 4 | 8.9 | 2.12 | 8197.6 | 235.5 |
| seed1 | 2K | 2 | 10.9 | 2.12 | 8197.3 | 235.5 |

YC seed0 在 1K→2K 明显学到更多动作并提升产量；YC seed1 在 1K→2K 产量几乎
不变，动作数量增加，正动作熵基本不变。因而 YC seed1 的问题不是“后期产量
塌缩”，而是动作组合集合对年份区分不足，且 seed0/seed1 的具体动作序列没有
逐年一致性。

## 跨 seed 差异

在 1K 和 2K，HL 与 YC 的 seed0/seed1 完整事件 signature 均没有逐年完全相同
的年份。2K 的平均产量差约为 HL 55.3 kg/ha、YC 227.7 kg/ha。说明两个站点
仍有随机种子敏感性，但不是同一种失败模式：HL 更接近资源调度收缩，YC 更接近
策略序列的 seed 依赖。

## 结论边界和后续建议

- 严格跨年 action-pair gate 仍然失败，不能据此宣称 HL/YC 已跨 seed 稳定。
- 但“2K 后完全塌缩、没有任何动作变化”的假设不成立，尤其是 YC seed1。
- 不建议立即跑 25K 或继续盲试 seed2/3/4。
- 如果确实要再挽救一次，最小成本方向是只对 YC seed1 的 2K checkpoint 做
  原生自动灌溉 replay，作为探索性检查；HL 先不做长训，因为 1K→2K 已显示
  资源策略收缩且没有明确指标改善。

## 审计产物

- 逐年明细：`benchmark_results/087_00_hl_yc_early_checkpoint_collapse_audit/087_00_action_detail.csv`
- checkpoint 汇总：`benchmark_results/087_00_hl_yc_early_checkpoint_collapse_audit/087_00_checkpoint_summary.csv`
- 1K→2K 转移：`benchmark_results/087_00_hl_yc_early_checkpoint_collapse_audit/087_00_within_seed_transition.csv`
- 跨 seed 对照：`benchmark_results/087_00_hl_yc_early_checkpoint_collapse_audit/087_00_crossseed_comparison.csv`
- 只读脚本：`src/audit_087_hl_yc_early_checkpoint_collapse.py`
