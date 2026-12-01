# YC PPO Slide 2 visual assets audit

## 状态

- `YC_PPO_SLIDE2_VISUAL_ASSETS_READY`
- 本轮只读取既有结果并生成图形；未训练、未重跑 validation/DSSAT、未修改 PPO/DSSAT/reward/action/mask，也未生成 PPTX。
- 图内数值均由既有 CSV 读取或由其直接计算；原始 CSV 未改写。

## 实际使用的数据文件

- `results/yc_ppo_s1_control_5complete_reproducibility.csv`
- `results/yc_ppo_s1_control_5complete_late_update_summary.csv`
- `results/yc_ppo_s1_control_rng5_checkpoint_validation.csv`（用于核验 RNG5 100K validation evidence）
- `docs/yc_ppo_original_seed1_multirng_control_reproducibility.md`
- `docs/yc_ppo_original_seed1_rng5_control_completion.md`

## 输出文件

1. 主图：`figures/slide2_rng_continuation_trajectory.png`；`figures/slide2_rng_continuation_trajectory.svg`
2. 数字卡：`figures/slide2_rng_key_numbers.png`；`figures/slide2_rng_key_numbers.svg`
3. setup card：`figures/slide2_rng_setup_card.png`；`figures/slide2_rng_setup_card.svg`
4. late-KL 备用图：`figures/slide2_rng_late_kl_descriptive.png`；`figures/slide2_rng_late_kl_descriptive.svg`
5. 16:9 layout mockup：`figures/slide2_layout_mockup.png`

## 主图 5 条轨迹实际数值

|   RNG |   75K mean yield (kg/ha) |   80K mean yield (kg/ha) |   85K mean yield (kg/ha) |   90K mean yield (kg/ha) |   95K mean yield (kg/ha) |   100K mean yield (kg/ha) |
|------:|-------------------------:|-------------------------:|-------------------------:|-------------------------:|-------------------------:|--------------------------:|
| 1.000 |                 8202.778 |                 8203.242 |                 8202.789 |                 8202.807 |                 8203.027 |                  8205.290 |
| 2.000 |                 8202.778 |                 8202.972 |                 8202.759 |                 8203.224 |                 8202.241 |                  5348.288 |
| 3.000 |                 8202.778 |                 8202.804 |                 8202.797 |                 8202.772 |                 8202.759 |                  8201.701 |
| 4.000 |                 8202.778 |                 8202.816 |                 8202.826 |                 8202.678 |                 8202.678 |                  8202.820 |
| 5.000 |                 8202.778 |                 8203.158 |                 8176.652 |                 8163.717 |                 8200.600 |                  8204.600 |

## 结论数字

- full collapse：`1/5`
- non-collapse：`4/5`
- collapse rate：`0.20`
- 100K yield range：`5348.288–8205.290 kg/ha`
- 100K mean / SD：`7632.540 / 1276.936 kg/ha`（SD 为 5 条完整 continuation 的样本标准差）

## Late-window approx_kl 备用诊断

| trajectory_class   | window   |   trajectory_count |   approx_kl_median |
|:-------------------|:---------|-------------------:|-------------------:|
| collapsed          | 85-90K   |                  1 |         0.00012239 |
| non_collapsed      | 85-90K   |                  4 |         0.00008145 |
| collapsed          | 90-95K   |                  1 |         0.00017191 |
| non_collapsed      | 90-95K   |                  4 |         0.00009551 |
| collapsed          | 95-100K  |                  1 |         0.00043120 |
| non_collapsed      | 95-100K  |                  4 |         0.00007670 |

该图明确标记为 descriptive only；它只展示 collapsed 与 non-collapse 轨迹的 late-window `approx_kl` 描述性差异，不构成因果证明，也不引入 KL intervention。

## 数据冲突检查

- 未发现数据冲突：**NO**。5 条 continuation 均具有 75K–100K 六个 checkpoint，且 collapse 字段与文档中的 1/5、0.20 一致。
- RNG0 按既有文档作为 infrastructure-censored 排除，不进入 5 条完整 continuation 的分母。

## 推荐 Slide 2 最终组合

主图放左侧，右上放 2×2 数字卡，右下放 setup card；底部保留一句 takeaway。late-KL 图建议作为备用图，不放入主版面，以免把 Slide 2 从‘同一 75K、仅 RNG 不同、结果分叉’的核心叙事带向机制解释。

最终组合：`figures/slide2_rng_continuation_trajectory.png` + `figures/slide2_rng_key_numbers.png` + `figures/slide2_rng_setup_card.png`；`figures/slide2_rng_late_kl_descriptive.png` 作为备用。

YC_PPO_SLIDE2_VISUAL_ASSETS_READY
