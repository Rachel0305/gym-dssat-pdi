# YC PPO Original seed1 RNG5 CONTROL completion

本报告执行 prompt 022：只新增一条 RNG5 CONTROL continuation，以补足完整 5-trajectory reproducibility baseline。

## Scope and fixed contract

- 本轮只新增 RNG5 CONTROL；不是 intervention、不是 KL-GUARD、不是 hyperparameter tuning。
- Starting point: `benchmark_results/222YCA_O1_yc_v1_original_seed1/models/YCA/YCA_half_split_stress_aware_maskableppo_seed1_ckpt75000.zip`; SHA256 `136180f604b58bcfe612909948db516c4aa00733041653f8b168542fc47f0141`; `num_timesteps=75000`.
- 恢复 policy/value weights、optimizer state、num_timesteps、learning-rate/clip-range schedule 及可恢复 metadata；仅重新初始化 continuation RNG=5。
- CONTROL: `target_kl=None`; no KL guard, entropy/clip/lr/GAE/gamma/network/reward/observation/action/mask/irrigation-fertilizer constraint changes.
- No training-year deletion/replacement, IC/cultivar change, augmentation, extra site/seed, or scientific-input change.
- Formal PPO/DQN/DSSAT code was not modified; the new 022 file is orchestration/evidence code only.

## RNG5 smoke and training

- Minimal YCA 2011 reset/first-step smoke: `benchmark_results/022_yc_ppo_seed1_rng5_control_completion/rng5_smoke.csv`; it passed before training.
- RNG5 completion manifest: `benchmark_results/022_yc_ppo_seed1_rng5_control_completion/isolated/rng5/completion_manifest.json`.
- Training metrics: `results/yc_ppo_s1_control_rng5_training_metrics.csv`; required scalar fields are present in the recorded event-derived table.
- Checkpoint validation: `results/yc_ppo_s1_control_rng5_checkpoint_validation.csv`; deterministic masked validation over 2014–2023 for 75K/80K/85K/90K/95K/100K.
- Final `model_num_timesteps`: `100056`.

## RNG0 handling

- RNG0 is `INFRASTRUCTURE_CENSORED`: its DSSAT native SIGFPE failures are not PPO collapse, RNG0 is not in the denominator, and RNG0 was not replaced, repaired, or rerun.
- Preserved RNG0 evidence remains under `benchmark_results/020_yc_ppo_seed1_multirng_control_screen/failed_attempts/` and the 021 completion directory.

## Complete 5-trajectory CONTROL baseline

分母固定为 RNG1/RNG2/RNG3/RNG4/RNG5；RNG0 不计入。

| RNG | 75K | 80K | 85K | 90K | 95K | 100K | best pre-100K | drop | collapse |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| 1 | 8202.778 | 8203.242 | 8202.789 | 8202.807 | 8203.027 | 8205.290 | 80000 / 8203.242 | -2.048 | False |
| 2 | 8202.778 | 8202.972 | 8202.759 | 8203.224 | 8202.241 | 5348.288 | 90000 / 8203.224 | 2854.935 | True |
| 3 | 8202.778 | 8202.804 | 8202.797 | 8202.772 | 8202.759 | 8201.701 | 80000 / 8202.804 | 1.103 | False |
| 4 | 8202.778 | 8202.816 | 8202.826 | 8202.678 | 8202.678 | 8202.820 | 85000 / 8202.826 | 0.005 | False |
| 5 | 8202.778 | 8203.158 | 8176.652 | 8163.717 | 8200.600 | 8204.600 | 80000 / 8203.158 | -1.442 | False |

- `collapse_count = 1/5`; `collapse_rate = 0.200`.
- 100K yield distribution: mean `7632.540`, SD `1276.936`, min `5348.288`, max `8205.290` kg/ha.
- Reproducibility CSV: `results/yc_ppo_s1_control_5complete_reproducibility.csv`.

## Late-KL secondary diagnostic

- `85-90K`: approx_kl collapsed `0.00012239` vs non-collapsed `0.00008145`; clip_fraction collapsed `0.00000000` vs non-collapsed `0.00000000`.
- `90-95K`: approx_kl collapsed `0.00017191` vs non-collapsed `0.00009551`; clip_fraction collapsed `0.00000000` vs non-collapsed `0.00000000`.
- `95-100K`: approx_kl collapsed `0.00043120` vs non-collapsed `0.00007670`; clip_fraction collapsed `0.00000000` vs non-collapsed `0.00000000`.
- 加入 RNG5 后，collapsed trajectories 是否仍伴随更高 late-window approx_kl：**YES**。
- Late summary CSV: `results/yc_ppo_s1_control_5complete_late_update_summary.csv`.
- This is descriptive only; it does not establish causality and no KL guard/intervention was run.

## Required answers

1. RNG5 是否完整跑到 100K？**YES**。
2. RNG5 是否 collapse？**FALSE**。
3. 完整 5 条中的 collapse_count：**1**。
4. collapse_rate：**0.200 (1/5)**。
5. 100K yield 分布：**mean=7632.540, SD=1276.936, min=5348.288, max=8205.290 kg/ha**。
6. collapsed trajectories 是否仍伴随更高 late approx_kl？**YES**，仅为描述性结果。
7. 最终决策：**COLLAPSE_SPARSE_1_OF_5**。

本轮结束；禁止自动继续 KL-GUARD、RNG6+、KL threshold 调整、PPO 调参、扩 seed、扩 Augmented 或扩 site。

YC_PPO_SEED1_RNG5_CONTROL_COMPLETION_COMPLETE
