# YC PPO Original seed1 KL-guard stabilization screen

This task executed a stabilization intervention.
It is not a repeat of diagnostic 017.

## Decision

Primary decision: **PAIRED_CONTROL_NONCOLLAPSE**.
CONTROL 100K mean yield: `8205.290` kg/ha; KL-GUARD 100K mean yield: `8201.719` kg/ha.
CONTROL own-best(75–95K)→100K drop: `-2.048` kg/ha; KL-GUARD drop: `1.112` kg/ha.

## Resume audit and guard semantics

- 75K checkpoint: `benchmark_results/222YCA_O1_yc_v1_original_seed1/models/YCA/YCA_half_split_stress_aware_maskableppo_seed1_ckpt75000.zip`; SHA256 `136180f604b58bcfe612909948db516c4aa00733041653f8b168542fc47f0141`.
- Policy/value weights, optimizer state, timestep, lr schedule metadata, and clip-range schedule metadata were recoverable.
- Python/NumPy/PyTorch/environment-year RNG states were not serialized; both branches reinitialized them identically with seed 1. This is a paired continuation from the same 75K training state, not an exact replay of the original formal stochastic trajectory.
- Effective KL guard threshold: `1.0e-04`; configured `target_kl`: `6.666666667e-05`.
- Logic evidence: `results/yc_ppo_s1_kl_guard_logic_test.csv`; resume evidence: `results/yc_ppo_s1_75k_resume_feasibility.csv`.

## Paired continuation

Both branches loaded the same 75K checkpoint and requested `25000` additional environment steps. Dense checkpoints were saved at 80K, 85K, 90K, 95K and 100K; 75K is retained as the copied starting-point reference under `benchmark_results/019_yc_ppo_seed1_kl_guard_screen/starting_point`.
- CONTROL manifest: `benchmark_results/019_yc_ppo_seed1_kl_guard_screen/control/training_manifest.json`.
- KL-GUARD manifest: `benchmark_results/019_yc_ppo_seed1_kl_guard_screen/klguard/training_manifest.json`.
- Execution provenance: the first train/validate phase invocations exited during their post-work phase handoff because the orchestrator attempted to read not-yet-created downstream CSVs; the underlying training/validation work had already completed. The phase routing was corrected, and no training or validation episode was rerun.

## Training metrics

- CONTROL metrics: `results/yc_ppo_s1_control_training_metrics.csv`; rows `173`.
- KL-GUARD metrics: `results/yc_ppo_s1_klguard_training_metrics.csv`; rows `173`.
- KL-GUARD trigger rate: `0.4855`; mean epochs attempted/completed `5.000/4.717`; mean optimizer steps completed `4.231`; updates with an optimizer step `1.0000`.
For 85–95K, `approx_kl` mean/median was CONTROL `0.00013002/0.00009468` versus KL-GUARD `0.00010503/0.00010590`; `clip_fraction` mean/median was CONTROL `0.00000000/0.00000000` versus KL-GUARD `0.00000000/0.00000000`. Thus the guard lowered the late mean KL in this paired run but did not produce a uniformly lower median KL or a distinct median clip reduction.
These are observed logged values. They establish whether the guard materially shortened optimization, but do not by themselves establish causality.

## Validation

CONTROL 100K: mean yield `8205.290`, SD `1089.853`, mean I `214.500`, mean N `240.000`, mean PFP_N `34.200`, mean WP_ET `2.265000`, invalid `0.0`, fallback `0.0`.
KL-GUARD 100K: mean yield `8201.719`, SD `1089.816`, mean I `211.500`, mean N `240.000`, mean PFP_N `34.180`, mean WP_ET `2.278000`, invalid `0.0`, fallback `0.0`.
- CONTROL validation: `results/yc_ppo_s1_control_checkpoint_validation.csv`.
- KL-GUARD validation: `results/yc_ppo_s1_klguard_checkpoint_validation.csv`.

## Stress-response policy monitoring

The 017 parity-gated fixed-state panel was reused; no new scientific state/action/mask contract was introduced. CONTROL policy panel: `results/yc_ppo_s1_control_fixed_state_policy.csv`; KL-GUARD policy panel: `results/yc_ppo_s1_klguard_fixed_state_policy.csv`; stress summary: `results/yc_ppo_s1_klguard_stress_policy_summary.csv`.
At 100K across the reused panel, weighted stress-state policy summaries were CONTROL top1/margin/entropy/P(I>0)/P(N>0) `0.7739/0.6981/0.7828/0.2586/0.3401` and KL-GUARD `0.6955/0.5767/0.9411/0.3135/0.3320`. This shows a distributional difference, not a standalone proof of stress-response preservation.
The summary contains `60` branch/checkpoint/stress-category groups and reports top-1 switching, top-1 probability, margin, entropy, P(I>0), P(N>0), and P(no-op).

## Contract boundary

The only scientific intervention was the fixed effective KL early-stop guard. CONTROL retained the loaded PPO hyperparameters. Observation, reward, action space, mask logic, irrigation/fertilizer constraints, training years, IC, cultivar, network, learning rate, clip range, entropy coefficient, n_steps, batch size, n_epochs, gamma, and GAE lambda were not changed. No additional seed, site, threshold, or tuning sweep was run.

## Required answers

1. 75K recoverability: `RESUME_AVAILABLE_WITH_REINITIALIZED_RNG`.
2. CONTROL 25K continuation: completed; see `benchmark_results/019_yc_ppo_seed1_kl_guard_screen/control/training_manifest.json`.
3. KL-GUARD 25K continuation: completed; see `benchmark_results/019_yc_ppo_seed1_kl_guard_screen/klguard/training_manifest.json`.
4. Effective KL threshold: `1.0e-04` (`PASS`).
5. CONTROL late degradation: `False` under the pre-registered gate.
6. KL-GUARD effect on 85–95K KL/clip displacement: For 85–95K, `approx_kl` mean/median was CONTROL `0.00013002/0.00009468` versus KL-GUARD `0.00010503/0.00010590`; `clip_fraction` mean/median was CONTROL `0.00000000/0.00000000` versus KL-GUARD `0.00000000/0.00000000`. Thus the guard lowered the late mean KL in this paired run but did not produce a uniformly lower median KL or a distinct median clip reduction.
7. Stress-response preservation: At 100K across the reused panel, weighted stress-state policy summaries were CONTROL top1/margin/entropy/P(I>0)/P(N>0) `0.7739/0.6981/0.7828/0.2586/0.3401` and KL-GUARD `0.6955/0.5767/0.9411/0.3135/0.3320`. This shows a distributional difference, not a standalone proof of stress-response preservation.
8. High-yield preservation: KL-GUARD 100K gate `True`.
9. Final allowed decision: `PAIRED_CONTROL_NONCOLLAPSE`.

YC_PPO_SEED1_KL_GUARD_SCREEN_COMPLETE
