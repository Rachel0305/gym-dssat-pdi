# YC PPO Original seed0@25K three-RNG fixed KL-GUARD retention screen

## Status and decision

- Primary decision: `SEED0_RETENTION_GUARD_NOT_SUPPORTED`.
- `YC_PPO_SEED0_25K_3RNG_RETENTION_SCREEN_COMPLETE`
- This is a screen with n=3 paired continuation RNGs; no significance test is claimed.

## Fixed starting point

- The common starting point is the new 025 CONTROL seed0@25K checkpoint, not the historical 055 checkpoint: `benchmark_results/025_yc_ppo_original_seed0_fixed_klguard_crossseed/control/models/YCA/yc_ppo_original_seed0_control_ckpt25000.zip`.
- SHA256: `4030904adb999bc7a51b678c975f05c69f6b123bf9fbdefae1bc58b00fa61eed`; archive/model `num_timesteps`: `25000` / `25000`.
- Optimizer state entries: archive `12`, loaded model `12`; schedule metadata was available and continuation was permitted.
- Existing 025 deterministic masked validation evidence: `results/yc_ppo_original_seed0_control_checkpoint_validation.csv`, `10` years, mean yield `8201.599` kg/ha, status `PASS`.
- The 25K validation rows in each 026 output are explicitly reused from this 025 deterministic start evidence; they are not re-labeled historical 055 data and are not counted as new training.

## Experimental contract

- Training seed remains Original seed0. CRNG1/2/3 are continuation RNG initializations after 25K, not PPO training seeds 1/2/3.
- Each pair loads the same policy/value weights, optimizer state, timestep and schedule metadata, then requests +75K steps to 100K. CONTROL uses `target_kl=None`; KL-GUARD uses configured `target_kl=6.666666667e-05`.
- Guard source semantics were rechecked as `approx_kl > 1.5 * target_kl`, giving effective threshold `1.0e-04`.
- Observation, reward, action space, mask logic, irrigation/fertilizer constraints, training/validation years, IC, cultivar, PPO hyperparameters and runtime wrapper are unchanged. The only scientific intervention is fixed KL-based update early stop.

## Continuation training

- All six continuation branches reached 100K with checkpoints at 35K, 50K, 75K and 100K; 25K is the common referenced start.
- Six training-metrics files were generated under `results/`; per-branch manifests are under `benchmark_results/026_yc_ppo_seed0_25k_3rng_klguard_retention_screen`.
- Guard trigger rates by CRNG: `[0.2865384615384615, 0.36538461538461536, 0.28076923076923077]`; frozen guard branches: `0`; all guard branches had real optimizer updates: `True`.

## Retention classifications

Retention applies collapse first, then retained: collapse if 100K yield <6500 or start−100K >1500; retained if 100K yield ≥7500 and start−100K ≤700; otherwise partial degradation.

| summary_type   | branch         | continuation_rng   | retained_count   |   retained_denominator | partial_degradation_count   | collapse_count   | yield_100K_mean    | yield_100K_sd      | mean_drop_25_to_100   | median_drop_25_to_100   | mean_paired_delta_yield_100K   | median_paired_delta_yield_100K   | minimum_paired_delta_yield_100K   | guard_retention_class_better_count   | guard_retention_class_worse_count   | guard_material_harm_count   | guard_frozen_count   |
|:---------------|:---------------|:-------------------|:-----------------|-----------------------:|:----------------------------|:-----------------|:-------------------|:-------------------|:----------------------|:------------------------|:-------------------------------|:---------------------------------|:----------------------------------|:-------------------------------------|:------------------------------------|:----------------------------|:---------------------|
| branch         | CONTROL        | ALL_3              | 2.0              |                      3 | 0.0                         | 1.0              | 7479.5352121988935 | 1251.3828346688583 | 722.0640309651693     | 0.321044921875          | not applicable                 | not applicable                   | not applicable                    | not applicable                       | not applicable                      | not applicable              | not applicable       |
| branch         | KL-GUARD       | ALL_3              | 1.0              |                      3 | 2.0                         | 0.0              | 7505.740656534831  | 680.0326926592885  | 695.8585866292318     | 730.6026306152344       | not applicable                 | not applicable                   | not applicable                    | not applicable                       | not applicable                      | not applicable              | not applicable       |
| paired         | PAIRED_SUMMARY | CRNG1/2/3          | not applicable   |                      3 | not applicable              | not applicable   | not applicable     | not applicable     | not applicable        | not applicable          | 26.2054443359375               | -731.7677917480469               | -1357.532211303711                | 1.0                                  | 2.0                                 | 2.0                         | 0.0                  |

## Pairwise 100K result

- Pairwise output: `results/yc_ppo_seed0_25k_3rng_control_vs_klguard_paired.csv`.
| CRNG   |   CONTROL 100K |   GUARD 100K |     Delta | CONTROL class   | GUARD class         | harm   |
|:-------|---------------:|-------------:|----------:|:----------------|:--------------------|:-------|
| CRNG1  |        8201.28 |      6843.75 | -1357.53  | RETAINED        | PARTIAL_DEGRADATION | True   |
| CRNG2  |        6034.56 |      8202.48 |  2167.92  | COLLAPSE        | RETAINED            | False  |
| CRNG3  |        8202.76 |      7471    |  -731.768 | RETAINED        | PARTIAL_DEGRADATION | True   |

- Paired Δyield mean/median/minimum: `26.205` / `-731.768` / `-1357.532` kg/ha.
- Guard retention class better/worse: `1` / `2`; material-harm pairs `2`.

## Update-window description

- Window output: `results/yc_ppo_seed0_25k_3rng_control_vs_klguard_update_windows.csv`; fixed windows are 25–35K, 35–50K, 50–75K and 75–100K.
- For a compact cross-window description, pooled 25–50K approx_kl mean was CONTROL `0.00009502` versus KL-GUARD `0.00006321`; pooled 50–100K was CONTROL `0.00010503` versus KL-GUARD `0.00008037`. The CSV retains the preregistered four windows and per-CRNG means/medians for all requested metrics.
- These are descriptive mechanism-supporting measurements only; they do not establish KL as the unique causal root.

## Historical context boundary

- 025 full-training seed0 is used only as background for the retention-failure phenotype. The primary denominator and comparison here are the six paired continuations from the same new 025@25K checkpoint.
- This screen tests the working post-acquisition retention hypothesis. A positive result would be retention evidence under YC/seed0/25K, not a claim of universal PPO-collapse prevention.

## Required answers

1. 025 seed0@25K located and verified: `True`; optimizer state recoverable: `True`; deterministic masked validation mean `8201.599` kg/ha.
2. Three CONTROL continuations complete to 100K: `True`.
3. Three KL-GUARD continuations complete to 100K: `True`.
4. CONTROL RETAINED/PARTIAL/COLLAPSE: `2/0/1`.
5. KL-GUARD RETAINED/PARTIAL/COLLAPSE: `1/2/0`.
6. Paired 100K Δyield by CRNG: `[{'continuation_rng': 'CRNG1', 'delta_yield_100K': -1357.532211303711}, {'continuation_rng': 'CRNG2', 'delta_yield_100K': 2167.9163360595703}, {'continuation_rng': 'CRNG3', 'delta_yield_100K': -731.7677917480469}]` kg/ha.
7. Material harm in any pair: `True`; count `2`.
8. Guard triggered and not frozen: rates `[0.2865384615384615, 0.36538461538461536, 0.28076923076923077]`; frozen count `0`.
9. Update magnitude direction: 25–50K pooled approx_kl CONTROL/GUARD `0.00009502/0.00006321`; 50–100K `0.00010503/0.00008037`. Consult the four-window CSV for consistency by CRNG.
10. Post-acquisition retention hypothesis support: `False` under this screen; this is not a universal causal claim.
11. Final allowed decision: `SEED0_RETENTION_GUARD_NOT_SUPPORTED`.

## Stop boundary

No fifth RNG, seed2, Augmented, other site, KL-threshold tuning, PPO hyperparameter change, or new intervention was started.

YC_PPO_SEED0_25K_3RNG_RETENTION_SCREEN_COMPLETE
