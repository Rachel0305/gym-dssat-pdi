# YC PPO Slide 3 fixed KL-GUARD rescue visual assets

## 状态

- `YC_PPO_SLIDE3_VISUAL_ASSETS_READY`
- 本轮只整理既有结果，未训练、未重跑 validation/DSSAT、未调参、未修改 PPO/DSSAT/reward/action/mask 逻辑，也未制作正式组会 PPT。
- 所有数值来自既有 CSV；75K 使用两份 checkpoint validation aggregate，80K–100K 另外与 CONTROL vs KL-GUARD comparison CSV 做了一致性核验。

## 1. 数据来源

- Rescue semantics and contract: `docs/yc_ppo_original_seed1_rng2_kl_guard_rescue.md`
- KL-GUARD training metrics: `results/yc_ppo_s1_rng2_klguard_training_metrics.csv`
- KL-GUARD validation: `results/yc_ppo_s1_rng2_klguard_checkpoint_validation.csv`
- CONTROL reference validation: `results/yc_ppo_s1_control_rng2_checkpoint_validation.csv`
- CONTROL vs KL-GUARD comparison: `results/yc_ppo_s1_rng2_control_vs_klguard.csv`
- Late update summary: `results/yc_ppo_s1_rng2_control_vs_klguard_late_update_summary.csv`
- Rescue decision: `results/yc_ppo_s1_rng2_klguard_rescue_decision.csv`
- Paired-validation semantic background: `docs/yc_ppo_original_seed1_5rng_klguard_paired_validation.md`

## 2. 输出文件

- 主图 CSV：`results/presentation_yc_ppo_slide3_rng2_control_vs_klguard_yield_trajectory.csv`
- 主图 PNG：`results/presentation_yc_ppo_slide3_rng2_control_vs_klguard_yield_trajectory.png`
- 辅助图 CSV：`results/presentation_yc_ppo_slide3_rng2_late_update_summary.csv`
- 辅助图 PNG：`results/presentation_yc_ppo_slide3_rng2_late_update_summary.png`
- Endpoint table：`results/presentation_yc_ppo_slide3_rng2_endpoint_table.csv`
- Key numbers：`results/presentation_yc_ppo_slide3_key_numbers.csv`
- 最小任务记录 PPTX：`docs/presentation_yc_ppo_slide3_fixed_klguard_assets.pptx`（已生成并通过 finalizer 结构/版式校验）

## 3. 主图含义

主图把同一条已知会 collapse 的 seed1 / RNG2 continuation 放在同一坐标系中比较。两条线共享 75K 起点，CONTROL 在 100K 降到 full-collapse 水平，固定 KL-GUARD 的 100K yield 明显更高，但仍低于约 8200 kg/ha 的正常高产平台。

|   checkpoint |   CONTROL mean yield (kg/ha) |   KL-GUARD mean yield (kg/ha) |   delta (kg/ha) |
|-------------:|-----------------------------:|------------------------------:|----------------:|
|       75.000 |                     8202.778 |                      8202.778 |           0.000 |
|       80.000 |                     8202.972 |                      8202.792 |          -0.180 |
|       85.000 |                     8202.759 |                      8202.725 |          -0.034 |
|       90.000 |                     8203.224 |                      8192.620 |         -10.603 |
|       95.000 |                     8202.241 |                      8117.060 |         -85.181 |
|      100.000 |                     5348.288 |                      7472.490 |        2124.202 |

## 4. 辅助图含义

辅助图采用 late-window `approx_kl` median，展示 CONTROL 与 KL-GUARD 的描述性 update-instability 差异。median 是本页作图口径；图中明确标注 descriptive only，不把该差异表述为因果证明。

| window   |   CONTROL approx_kl median |   KL-GUARD approx_kl median |   delta (guard - control) |
|:---------|---------------------------:|----------------------------:|--------------------------:|
| 85-90K   |                 0.00012239 |                  0.00013869 |                0.00001631 |
| 90-95K   |                 0.00017191 |                  0.00015498 |               -0.00001693 |
| 95-100K  |                 0.00043120 |                  0.00014041 |               -0.00029079 |

## 5. Endpoint comparison at 100K

| branch   |   mean_yield_100k |   mean_irrigation_100k |   mean_n_100k |   pfp_n_100k |   wp_et_100k | collapse_status               |   delta_yield_vs_control |
|:---------|------------------:|-----------------------:|--------------:|-------------:|-------------:|:------------------------------|-------------------------:|
| CONTROL  |          5348.288 |                 45.000 |        40.000 |      133.730 |        1.669 | full-collapse                 |                    0.000 |
| KL-GUARD |          7472.490 |                177.000 |       116.000 |       65.940 |        2.091 | non-collapse / partial rescue |                 2124.202 |

## 6. Slide-ready key numbers

- CONTROL 100K yield: `5348.288 kg/ha`
- KL-GUARD 100K yield: `7472.490 kg/ha`
- Yield recovery vs CONTROL: `+2124.202 kg/ha`
- Effective KL threshold: `1.0e-04`
- Guard triggered: **TRUE**, trigger rate `0.664740`
- Guard not frozen: **TRUE**, optimizer-step fraction `1.000000`

## 7. 推荐页标题

1. 第一次干预：固定 KL guard 能部分救回已知坍缩轨迹
2. Fixed KL guard can partially rescue a known collapsing trajectory

## 8. 推荐一句话 takeaway

- 固定 KL guard 把已知 RNG2 坍缩轨迹从 100K 的低产状态部分拉回，但没有完全恢复高产平台。
- 这次干预有效降低了 late-window instability，并显著抬高了 100K yield。
- Fixed KL guard partially rescued a known collapse, recovering `+2124.202 kg ha$^{-1}$ at 100K.

## 9. 推荐口头汇报说法

这一页看的是一条已经知道会 collapse 的 RNG2 轨迹。CONTROL 从相同的 75K checkpoint 继续到 100K 后，yield 降到 5348.288 kg/ha。我们只加入固定 KL guard，保持其他 PPO/DSSAT 契约不变，100K yield 回到 7472.490 kg/ha，较 CONTROL 高 2124.202 kg/ha。与此同时，late-window 的 approx_kl median 整体下降，说明 guard 的作用方向与抑制后期 update instability 一致，但这仍是一次 partial rescue，不等于完全恢复，也不单独证明因果机制。

## 10. 缺失字段、口径限制与冲突

- 本页所需的 yield、I、N、PFP_N、WP_ET、approx_kl、effective threshold、trigger rate 和 non-freezing evidence 均有既有来源，未伪造缺失字段。
- `control_vs_klguard.csv` 没有 75K 行，因此 75K 轨迹点使用两份 checkpoint validation aggregate；80K–100K 已逐点与 comparison CSV 核对。
- late-KL 图使用 median，属于 descriptive only；不扩展到机制因果结论。
- 数据冲突：**NO**。
- GitHub backup：本轮未执行 push。当前任务未提供单独的远程写入确认，项目保护规则要求 push 前先获得明确授权；生成文件已保留在本地仓库路径。

## 11. 推荐 Slide 3 组合

主图放左侧作为 hero panel，右侧放 key numbers，右下或页底放 endpoint table / 一句 takeaway。late-KL 辅助图建议作为小型 inset 或备用图，仅在需要解释‘为什么方向上像 rescue’时使用，并保留 descriptive-only 限定。

YC_PPO_SLIDE3_VISUAL_ASSETS_READY
