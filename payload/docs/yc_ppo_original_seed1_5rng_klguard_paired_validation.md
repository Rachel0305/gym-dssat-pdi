# YC PPO Original seed1 5-RNG fixed KL-GUARD paired validation

## Decision

Primary decision: **KL_GUARD_MULTIRNG_PROMISING**.

This is a descriptive n=5 continuation-set validation. RNG0 remains infrastructure-censored and is excluded; no significance test or population-level collapse-rate claim is made.

## Contract and provenance

- Common 75K checkpoint: `benchmark_results/222YCA_O1_yc_v1_original_seed1/models/YCA/YCA_half_split_stress_aware_maskableppo_seed1_ckpt75000.zip`; SHA256 `136180f604b58bcfe612909948db516c4aa00733041653f8b168542fc47f0141`; `num_timesteps=75000`.
- New KL-GUARD continuations: RNG1, RNG3, RNG4, RNG5; each requested 25,000 environment steps and checkpoints 80K/85K/90K/95K/100K. RNG2 is reused from 023 and was not rerun.
- Fixed configured `target_kl=6.666666667e-05`; source semantics give effective threshold `1.0e-04`. No threshold sweep or hyperparameter tuning was performed.
- The only scientific intervention in new branches was the fixed KL-based update early stop. Observation, reward, action space, mask logic, irrigation/fertilizer constraints, training years, IC, cultivar, augmentation, network, learning rate, clip range, n_steps, batch size, n_epochs, gamma, and GAE were not changed.
- PPO/DQN/DSSAT source logic was not modified. Validation is deterministic masked 2014–2023.

## Completion and group summary

- All four new KL-GUARD branches reached 100K: **YES**.
- CONTROL collapse count/rate: `1/5` (`0.200`).
- KL-GUARD collapse count/rate: `0/5` (`0.000`).
- RNG2: CONTROL full-collapse=`True`; KL-GUARD full-collapse=`False`; status=`non-collapse / partial degradation`.
- RNG1/3/4/5 material-harm count: `0`.
- All KL-GUARD branches had real optimizer updates/non-freezing: **TRUE**.

### Paired 100K yields

| RNG | CONTROL 100K | KL-GUARD 100K | Δ yield | CONTROL collapse | KL-GUARD collapse | material harm |
|---:|---:|---:|---:|:---:|:---:|:---:|
| 1 | 8205.290 | 8201.719 | -3.572 | False | False | False |
| 2 | 5348.288 | 7472.490 | 2124.202 | True | False | False |
| 3 | 8201.701 | 8201.771 | 0.070 | False | False | False |
| 4 | 8202.820 | 8202.971 | 0.151 | False | False | False |
| 5 | 8204.600 | 8202.665 | -1.935 | False | False | False |

- Pairwise mean/median/min Δyield: `423.783` / `0.070` / `-3.572` kg/ha.

## Training evidence

- RNG1: metrics `results/yc_ppo_s1_rng1_klguard_training_metrics.csv`; trigger rate `0.4855`; mean completed epochs `4.7168`; mean optimizer steps `4.2312`; optimizer-step fraction `1.0000`; not frozen=`True`.
- RNG2: metrics `results/yc_ppo_s1_rng2_klguard_training_metrics.csv`; trigger rate `0.6647`; mean completed epochs `4.2428`; mean optimizer steps `3.5780`; optimizer-step fraction `1.0000`; not frozen=`True`.
- RNG3: metrics `results/yc_ppo_s1_rng3_klguard_training_metrics.csv`; trigger rate `0.3468`; mean completed epochs `4.7572`; mean optimizer steps `4.4104`; optimizer-step fraction `1.0000`; not frozen=`True`.
- RNG4: metrics `results/yc_ppo_s1_rng4_klguard_training_metrics.csv`; trigger rate `0.2948`; mean completed epochs `4.8728`; mean optimizer steps `4.5780`; optimizer-step fraction `1.0000`; not frozen=`True`.
- RNG5: metrics `results/yc_ppo_s1_rng5_klguard_training_metrics.csv`; trigger rate `0.4566`; mean completed epochs `4.5896`; mean optimizer steps `4.1329`; optimizer-step fraction `1.0000`; not frozen=`True`.

## Preserved engineering attempt

- RNG1 的第一次 024 编排 attempt 已保留在 `benchmark_results/024_yc_ppo_seed1_5rng_klguard_paired_validation/klguard_rng1/training_failure_manifest.json`。训练本体与 5 个 checkpoint 已完成；失败发生在 post-training TensorBoard metrics 抽取调用遗漏，未发生 PPO/DSSAT 逻辑失败。修复后仅补做 metrics 抽取，未重跑 RNG1 训练，也未覆盖 checkpoint。

## Checkpoint validation evidence

- RNG1 (new 024 validation): `results/yc_ppo_s1_rng1_klguard_checkpoint_validation.csv`; checkpoints 75K/80K/85K/90K/95K/100K; 10 validation years per checkpoint.
- RNG2 (reused from 023): `results/yc_ppo_s1_rng2_klguard_checkpoint_validation.csv`; checkpoints 75K/80K/85K/90K/95K/100K; 10 validation years per checkpoint.
- RNG3 (new 024 validation): `results/yc_ppo_s1_rng3_klguard_checkpoint_validation.csv`; checkpoints 75K/80K/85K/90K/95K/100K; 10 validation years per checkpoint.
- RNG4 (new 024 validation): `results/yc_ppo_s1_rng4_klguard_checkpoint_validation.csv`; checkpoints 75K/80K/85K/90K/95K/100K; 10 validation years per checkpoint.
- RNG5 (new 024 validation): `results/yc_ppo_s1_rng5_klguard_checkpoint_validation.csv`; checkpoints 75K/80K/85K/90K/95K/100K; 10 validation years per checkpoint.

## Late-window update comparison

The following rows are descriptive. They compare the recorded CONTROL and KL-GUARD update metrics for 85–90K, 90–95K and 95–100K; missing CONTROL instrumentation is reported as `unknown / insufficient evidence`.

- Late summary: `results/yc_ppo_s1_5rng_control_vs_klguard_late_update_summary.csv`.
- `85-90K`: available-RNG mean of per-RNG means CONTROL/KL-GUARD approx_kl `0.00015858`/`0.00010414`; mean of per-RNG medians `0.00009012`/`0.00008584`; guard lower mean=`True`, guard lower median=`True`.
- `90-95K`: available-RNG mean of per-RNG means CONTROL/KL-GUARD approx_kl `0.00022005`/`0.00011942`; mean of per-RNG medians `0.00010684`/`0.00009905`; guard lower mean=`True`, guard lower median=`True`.
- `95-100K`: available-RNG mean of per-RNG means CONTROL/KL-GUARD approx_kl `0.00023677`/`0.00013289`; mean of per-RNG medians `0.00014636`/`0.00011916`; guard lower mean=`True`, guard lower median=`True`.
- Interpretation: guard appears to lower late-window update magnitude only where the paired descriptive means/medians are lower; this does not establish KL causality for collapse.
- RNG2’s 95–100K high-KL behavior is compared in the same file against the reused 023 metrics. RNG5’s transient disturbance is compared descriptively; no causal claim is made.

## Output files

- New training metrics: `results/yc_ppo_s1_rng1_klguard_training_metrics.csv, results/yc_ppo_s1_rng3_klguard_training_metrics.csv, results/yc_ppo_s1_rng4_klguard_training_metrics.csv, results/yc_ppo_s1_rng5_klguard_training_metrics.csv`.
- New checkpoint validation: `results/yc_ppo_s1_rng1_klguard_checkpoint_validation.csv, results/yc_ppo_s1_rng3_klguard_checkpoint_validation.csv, results/yc_ppo_s1_rng4_klguard_checkpoint_validation.csv, results/yc_ppo_s1_rng5_klguard_checkpoint_validation.csv`.
- Paired comparison: `results/yc_ppo_s1_5rng_control_vs_klguard_paired.csv`.
- Late summary: `results/yc_ppo_s1_5rng_control_vs_klguard_late_update_summary.csv`.
- Group summary: `results/yc_ppo_s1_5rng_klguard_summary.csv`.
- Decision: `results/yc_ppo_s1_5rng_klguard_decision.csv`.

## Stop boundary

No RNG6+, threshold change, PPO hyperparameter change, seed expansion, augmentation, site expansion, or new intervention was run.

YC_PPO_SEED1_5RNG_KL_GUARD_VALIDATION_COMPLETE
