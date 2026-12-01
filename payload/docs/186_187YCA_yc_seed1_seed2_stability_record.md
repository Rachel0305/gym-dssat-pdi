# YC 2K weather forecast seed1/seed2 stability summary

两次实验均为从零开始的 paired 2K：forecast 与 matched no-forecast 使用同一 reward、动作网格、安全约束和年份切分，仅 seed 不同。

| seed | yield delta | WP_ET delta | PFP_N delta | weighted WP_ET delta | weighted PFP_N delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| seed1 | 847.88 | 0.168 | 5.960 | 0.154 | 6.526 |
| seed2 | 5.65 | 0.020 | 0.020 | 0.018 | 0.024 |

## 结论

- 两个 seed 的 2K forecast 在 yield、WP_ET 和 PFP_N 方向上均不低于 no-forecast。
- 但 seed1 的 yield 优势约 848 kg/ha，seed2 仅约 6 kg/ha，效果大小高度依赖 seed。
- 既有 5K forecast 全零动作坍缩，因此 YC 当前应选择 2K checkpoint，不继续直接扩展 5K。
- YC 可作为“共享框架下方向上可迁移、但收益幅度不稳定”的案例，而不是稳定的大幅天气预报收益案例。
