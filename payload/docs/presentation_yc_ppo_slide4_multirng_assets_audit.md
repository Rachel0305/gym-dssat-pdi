# YC PPO Slide 4 fixed KL-GUARD multirng visual assets audit

## 状态

- `KL_GUARD_MULTIRNG_PROMISING`
- 本轮只整理已有 024 五-RNG paired validation 结果，未训练、未重跑 validation、未重跑 DSSAT、未调参、未修改 PPO/DSSAT 逻辑，也未制作最终组会 PPT。
- 已生成一个明确标注 `BACKUP ONLY`、`NOT the final group-meeting deck` 的归档 PPTX。

## 1. 数据来源与范围

- 主语义报告：`docs/yc_ppo_original_seed1_5rng_klguard_paired_validation.md`。该报告给出 seed1、同一 75K checkpoint、RNG1–RNG5 paired continuation 的主判定。
- 端点配对：`results/yc_ppo_s1_5rng_control_vs_klguard_paired.csv`。Figure 1、summary cards 和 endpoint 数字以此为主。
- late update：`results/yc_ppo_s1_5rng_control_vs_klguard_late_update_summary.csv`。Figure 4 使用已有 per-RNG late-window approx_kl mean，并同时保留 median。
- group summary：`results/yc_ppo_s1_5rng_klguard_summary.csv`；decision：`results/yc_ppo_s1_5rng_klguard_decision.csv`。
- checkpoint trajectory：CONTROL 使用已有 `yc_ppo_s1_control_checkpoint_validation.csv`（RNG1）和 `yc_ppo_s1_control_rng2/3/4/5_checkpoint_validation.csv`；KL-GUARD 使用已有 `yc_ppo_s1_rng1/2/3/4/5_klguard_checkpoint_validation.csv`。每个文件仅读取 75K–100K aggregate 行。
- RNG2 的 KL-GUARD 分支沿用 023 已有 continuation；RNG1/3/4/5 来自 024。主分析仍以 024 报告定义的五-RNG paired validation 为准。

## 2. 是否只读既有结果

- **YES**。本轮没有新训练、没有 validation/DSSAT 重跑、没有正式实验、没有新的调参或统计检验。
- 仅用既有 endpoint、late-update、group summary、decision 和 checkpoint validation CSV 计算展示表与图。
- 训练年份、validation 年份、观测/奖励/动作/mask、灌溉/施肥约束和 PPO/DSSAT 逻辑均未改动。

## 3. 关键数字核对

|   RNG |   CONTROL 100K |   KL-GUARD 100K |   Δyield | CONTROL collapse   | KL-GUARD collapse   | material harm   |
|------:|---------------:|----------------:|---------:|:-------------------|:--------------------|:----------------|
|     1 |        8205.29 |         8201.72 |   -3.572 | False              | False               | False           |
|     2 |        5348.29 |         7472.49 | 2124.2   | True               | False               | False           |
|     3 |        8201.7  |         8201.77 |    0.07  | False              | False               | False           |
|     4 |        8202.82 |         8202.97 |    0.151 | False              | False               | False           |
|     5 |        8204.6  |         8202.67 |   -1.935 | False              | False               | False           |

- CONTROL full collapse: `1/5`。
- KL-GUARD full collapse: `0/5`。
- RNG2 Δyield at 100K: `+2124.202 kg ha^-1`。
- Other four RNGs: `RNG1 -3.572`, `RNG3 +0.070`, `RNG4 +0.151`, `RNG5 -1.935 kg ha^-1`，均为小幅变化。
- Material harm: `0/5`，按 024 paired CSV 的 `material_harm` 字段直接计数，未另造阈值。
- Mean/median paired Δyield: `+423.783` / `+0.070 kg ha^-1`。
- 024 decision：`KL_GUARD_MULTIRNG_PROMISING`；RNG2 状态：`non-collapse / partial degradation`。

## 4. 图表含义

- Figure 1 `slide4_multirng_paired_100k`：每个 RNG 的 CONTROL 与 KL-GUARD 100K mean yield 用连接线配对；RNG2 单独强调，标出 `full collapse to non-collapse` 和 `partial rescue, not full restoration`。
- Figure 2 `slide4_multirng_summary_cards`：四个必需卡片为 CONTROL `1/5`、KL-GUARD `0/5`、RNG2 `+2,124.202`、material harm `0/5`。
- Figure 3 `slide4_multirng_checkpoint_trajectories`：粗线是 RNG1–RNG5 的组均值，浅线是个体 paired continuation；RNG2 100K 仍低于约 8200 kg ha^-1 plateau。
- Figure 4 `slide4_multirng_late_approx_kl`：展示每个 late window 的 `KL-GUARD − CONTROL` approx_kl mean；RNG1/2/3/5 为负，RNG4 为正。图中明确 `descriptive only; not causal`，并说明 mean/median across RNGs 并非完全一致。

## 5. 输出 CSV

- `results/presentation_yc_ppo_slide4_multirng_paired_100k.csv`：每个 RNG 一行，含 endpoint、collapse 和 material-harm flags。
- `results/presentation_yc_ppo_slide4_multirng_summary.csv`：聚合 collapse、material harm、RNG2、mean/median Δyield。
- `results/presentation_yc_ppo_slide4_checkpoint_trajectories.csv`：5 RNG × 6 checkpoint × 2 treatment，共 60 行。
- `results/presentation_yc_ppo_slide4_late_kl_summary.csv`：late-window per-RNG × treatment approx_kl mean/median。
- `results/presentation_yc_ppo_slide4_key_numbers.csv`：PPT 手工排版所需简洁数字和边界。

## 6. 推荐本页结论

`KL_GUARD_MULTIRNG_PROMISING`。Fixed KL-GUARD 在 seed1 的五条 paired RNG continuation 中把 full collapse 从 1/5 降到 0/5，主要贡献来自 RNG2 的显著 partial rescue，其他四条 continuation 变化很小且未见 material harm。这个结论只适用于 seed1 multirng paired validation。

必须保留的限定：
- `RNG2 remains partial degradation relative to the ~8200 plateau`。
- `approx_kl evidence is descriptive only`，不能说 KL-GUARD 证明了因果关系。
- `this page is seed1 multirng paired validation, not cross-seed generalization`。

## 7. 建议的讲述顺序

1. 上一页在单条已知 collapse 轨迹 RNG2 上看到 fixed KL-GUARD 能部分救回。
2. 本页进一步问：这是不是单条轨迹偶然现象。
3. 在同一个 75K checkpoint 上比较五条 paired RNG continuation。
4. 结果是 CONTROL `1/5` collapse，KL-GUARD `0/5`，RNG2 `+2124.202 kg ha^-1`，其余四条近乎不变且未见 material harm。
5. 因而本页给出 `KL_GUARD_MULTIRNG_PROMISING`，但不是 fully solved；下一自然问题是能否跨 seed 泛化。

## 8. 不应过度解读

- `0/5 collapse` 是这个 seed1 continuation set 的描述性结果，不是总体 collapse rate，也不是普适有效性证明。
- RNG2 是 partial rescue，不是 fully restored；100K 仍低于约 8200 kg ha^-1 plateau。
- `material harm: 0/5` 直接沿用 024 paired result 的 material-harm flag 口径，不等于证明所有资源指标或所有场景均无影响。
- approx_kl 的方向性支持是 descriptive only；RNG4 未降低，不能总结为统一定律。

## 9. 归档 PPT 与 GitHub 备份

- 归档 PPT：`docs/presentation_yc_ppo_slide4_multirng_assets_backup_only.pptx`，首页明确 `BACKUP ONLY` 和 `NOT the final group-meeting deck`。
- 待备份文件列表：本审计 md、5 个 CSV、`results/presentation_assets/slide4/` 下 4 组 PNG/SVG、归档 PPTX，以及本轮生成脚本。
- GitHub push：本轮未执行。项目保护规则要求远程写入前取得明确授权；本地文件已保留，未将大型模型、缓存或原始 daily 输出加入备份。

## 10. 交付 marker

`YC_PPO_SLIDE4_MULTIRNG_VISUAL_ASSETS_READY`
