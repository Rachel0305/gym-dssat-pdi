# YC PPO Original seed1 multi-RNG CONTROL reproducibility screen

This report implements prompt 020. It estimates collapse reproducibility under the reinitialized-continuation protocol, not exact replay of the historical formal stochastic trajectory.

## Protocol and provenance

- Common starting point: `benchmark_results/222YCA_O1_yc_v1_original_seed1/models/YCA/YCA_half_split_stress_aware_maskableppo_seed1_ckpt75000.zip`; SHA256 `136180f604b58bcfe612909948db516c4aa00733041653f8b168542fc47f0141`; checkpoint `num_timesteps=75000`.
- Resume evidence: `results/yc_ppo_s1_75k_resume_feasibility.csv`. The earlier audit established recoverable policy/value weights, optimizer state, timestep, and schedules, with RNG states reinitialized rather than serialized.
- 018B CONTROL/RNG1 is reused without rerun: training `results/yc_ppo_s1_control_training_metrics.csv`; validation `results/yc_ppo_s1_control_checkpoint_validation.csv`; manifest `benchmark_results/019_yc_ppo_seed1_kl_guard_screen/control/training_manifest.json`.
- New continuations: RNG0, RNG2, RNG3, RNG4, each requested exactly 25,000 additional environment steps and checkpoints 80K/85K/90K/95K/100K. New branch manifests are under `benchmark_results/020_yc_ppo_seed1_multirng_control_screen`.
- CONTROL only: `target_kl=None`; no KL guard, retuning, extra RNG, site, seed, variant, augmentation, or held-out-driven decision was added.
- The new script is orchestration/evidence code only: `src/run_yc_ppo_seed1_multirng_control_020.py`. PPO/DSSAT source code and formal model checkpoints were not edited. An early aborted attempt did reuse the 017 log directory before isolation was fixed; that touched 017 log evidence is not used for this 020 analysis and the aborted artifacts are preserved below.
- Aborted engineering partials were preserved and excluded: `benchmark_results/020_yc_ppo_seed1_multirng_control_screen/failed_attempts/attempt_01_shared_017_output_root_rng0, benchmark_results/020_yc_ppo_seed1_multirng_control_screen/failed_attempts/attempt_02_runtime_patch_not_applied_rng0, benchmark_results/020_yc_ppo_seed1_multirng_control_screen/failed_attempts/attempt_03_rng0_dssat_2011_floating_point_exception`.

## Per-trajectory validation summary

Validation is deterministic and uses the existing 2014–2023 YCA protocol. The 75K row set for each new RNG is the byte-identical 018B deterministic reference; 80K–100K rows are new validation replays.

| RNG | 75K | 80K | 85K | 90K | 95K | 100K | best pre-100K | drop to 100K | collapse |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0 | 8202.778 | 8203.186 | 8202.805 | unknown / insufficient evidence | unknown / insufficient evidence | unknown / insufficient evidence | 80000 / 8203.186 | unknown / insufficient evidence | unknown / insufficient evidence |
| 1 | 8202.778 | 8203.242 | 8202.789 | 8202.807 | 8203.027 | 8205.290 | 80000 / 8203.242 | -2.048 | False |
| 2 | 8202.778 | 8202.972 | 8202.759 | 8203.224 | 8202.241 | 5348.288 | 90000 / 8203.224 | 2854.935 | True |
| 3 | 8202.778 | 8202.804 | 8202.797 | 8202.772 | 8202.759 | 8201.701 | 80000 / 8202.804 | 1.103 | False |
| 4 | 8202.778 | 8202.816 | 8202.826 | 8202.678 | 8202.678 | 8202.820 | 85000 / 8202.826 | 0.005 | False |

## Required answers

1. Collapse count: `1` among `4` complete 100K trajectories; RNG0 collapse status is `unknown / insufficient evidence`, so the fixed 5-run count is unknown.
2. Collapse rate: `unknown / insufficient evidence` (`1/5; complete denominator unavailable if unknown`).
3. 100K yield distribution: available `4/5`; mean `7489.525`, SD `1427.492`, min `5348.288`, max `8205.290` kg/ha; full 5-trajectory distribution is unknown / insufficient evidence.
4. Collapse after 85–95K: Among collapsed trajectories, first <7000 crossings were `100000`; first <6500 crossings were `100000`. This is a checkpoint-level description, not an exact onset estimate.
5. Late `approx_kl` medians, collapsed vs non-collapsed: 85-90K: collapsed=0.00012239, non-collapsed=0.00006408; 90-95K: collapsed=0.00017191, non-collapsed=0.00008809; 95-100K: collapsed=0.00043120, non-collapsed=0.00008036.
   Late `clip_fraction` medians, collapsed vs non-collapsed: 85-90K: collapsed=0.00000000, non-collapsed=0.00000000; 90-95K: collapsed=0.00000000, non-collapsed=0.00000000; 95-100K: collapsed=0.00000000, non-collapsed=0.00000000.
   These are descriptive pooled trajectory-level summaries. They do not establish that KL or clipping caused collapse; empty class cells are `unknown / insufficient evidence`.
6. Final decision: `unknown / insufficient evidence`.

## Additional fixed-count checks

- Among the `4` complete trajectories, >1000 kg/ha own-best-to-100K decline: `1`; >1500 kg/ha decline: `1`.
- Among the complete trajectories, ending below 7000 kg/ha: `1`; below 6500 kg/ha: `1`. The 5-run counts are unknown / insufficient evidence.
- Historical 017 formal collapse was excluded from the denominator and rate: `docs/yc_ppo_original_seed1_75k_100k_collapse_diagnostic.md`.

## Output evidence

- Reproducibility table: `results/yc_ppo_s1_control_multirng_reproducibility.csv`.
- Late-update table: `results/yc_ppo_s1_control_multirng_late_update_summary.csv`.
- RNG0 training metrics: `results/yc_ppo_s1_control_rng0_training_metrics.csv`.
- RNG2 training metrics: `results/yc_ppo_s1_control_rng2_training_metrics.csv`.
- RNG3 training metrics: `results/yc_ppo_s1_control_rng3_training_metrics.csv`.
- RNG4 training metrics: `results/yc_ppo_s1_control_rng4_training_metrics.csv`.
- RNG0 checkpoint validation: `results/yc_ppo_s1_control_rng0_checkpoint_validation.csv`.
- RNG2 checkpoint validation: `results/yc_ppo_s1_control_rng2_checkpoint_validation.csv`.
- RNG3 checkpoint validation: `results/yc_ppo_s1_control_rng3_checkpoint_validation.csv`.
- RNG4 checkpoint validation: `results/yc_ppo_s1_control_rng4_checkpoint_validation.csv`.
- RNG1 evidence remains the 018B files listed above; it was not rerun.

## Scope stop

The planned 5-RNG CONTROL screen is incomplete because RNG0 did not reach 100K. No KL-GUARD continuation, additional RNG, hyperparameter change, new site, new seed, or augmented variant was run.

YC_PPO_SEED1_MULTIRNG_CONTROL_SCREEN_INCOMPLETE
