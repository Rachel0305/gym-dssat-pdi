# YC PPO Original seed0 fixed KL-GUARD cross-training-seed replication

## Status

- Primary decision: `SEED0_KL_GUARD_NOT_SUPPORTED`.
- `YC_PPO_ORIGINAL_SEED0_FIXED_KLGUARD_CROSSSEED_COMPLETE`
- This is a paired-by-training-seed comparison: both branches start from a new PPO seed0 training run; after a KL early-stop intervention changes epoch count, exact stepwise RNG parity is not claimed.

## Contract and provenance

- Prompt: `prompt_01/025_codex_prompt_025_yc_ppo_original_seed0_fixed_klguard_crossseed.md`.
- Historical Original seed0 contract/config source: `benchmark_results/055_00_yca_lowIC_expanded_action_maskableppo/configs/055_00_yca_lowIC_expanded_action_maskableppo.json`.
- Runtime wrapper: `LateIrrigationReserveMaskWrapper via 040_28/040_36 chain`; station/site `YCA/YC`; input profile `lowIC`.
- Training seed: `0`; train years `[2004, 2005, 2006, 2007, 2008, 2009, 2010, 2011, 2012, 2013]`; validation years `[2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023]`.
- Observation: raw `046_02_raw_observation`, no normalization and no weather forecast. Action grid: irrigation `[0,15,30,45]` mm × nitrogen `[0,40,80,120]` kg/ha. Reward, safety masks, irrigation/fertilizer constraints, IC, cultivar, network and PPO hyperparameters are inherited from the existing 055/042_10/032_22 path.
- Fixed guard: configured `target_kl=6.666666667e-05`; source condition `if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:`; effective threshold `1.0e-04`.
- The only scientific intervention is fixed KL-based update early stop. The new file is an orchestration/provenance layer; existing PPO/DSSAT source files were not edited.

## Smoke gate

- Evidence: `benchmark_results/025_yc_ppo_original_seed0_fixed_klguard_crossseed/smoke_manifest.json`; both branches passed the isolated 2K smoke before formal training.

## Formal training

- CONTROL manifest: `benchmark_results/025_yc_ppo_original_seed0_fixed_klguard_crossseed/control/training_manifest.json`; metrics `results/yc_ppo_original_seed0_control_training_metrics.csv` (694 rows).
- KL-GUARD manifest: `benchmark_results/025_yc_ppo_original_seed0_fixed_klguard_crossseed/klguard/training_manifest.json`; metrics `results/yc_ppo_original_seed0_klguard_training_metrics.csv` (694 rows).
- New CONTROL completed to 100K: `True`. New KL-GUARD completed to 100K: `True`.
- KL-GUARD trigger rate `0.354467`; mean completed epochs `4.833333`; mean optimizer steps `4.432277`; optimizer-step fraction `1.000000`; real optimizer updates/non-frozen `True`.

## Checkpoint validation

- CONTROL validation: `results/yc_ppo_original_seed0_control_checkpoint_validation.csv`.
- KL-GUARD validation: `results/yc_ppo_original_seed0_klguard_checkpoint_validation.csv`.

| branch   |   checkpoint_step |   mean_yield_kg_ha |   sd_yield_kg_ha |   mean_I_mm |   mean_N_kg_ha |   mean_PFP_N |   mean_WP_ET |   invalid |   fallback |
|:---------|------------------:|-------------------:|-----------------:|------------:|---------------:|-------------:|-------------:|----------:|-----------:|
| CONTROL  |             25000 |            8201.6  |          1091.43 |       228   |            240 |        34.16 |        2.219 |         0 |          0 |
| CONTROL  |             50000 |            6825.95 |          2209.92 |        75   |            240 |        28.45 |        2.005 |         0 |          0 |
| CONTROL  |             75000 |            6140.8  |          2239.44 |        45   |            152 |        40.74 |        1.899 |         0 |          0 |
| CONTROL  |            100000 |            6072.49 |          2360.54 |        45   |            160 |        37.95 |        1.879 |         0 |          0 |
| KL-GUARD |             25000 |            6418.45 |          2188.01 |        60   |            240 |        26.74 |        1.92  |         0 |          0 |
| KL-GUARD |             50000 |            5884.91 |          2450.02 |        49.5 |            240 |        24.53 |        1.76  |         0 |          0 |
| KL-GUARD |             75000 |            6762.93 |          1794.86 |        73.5 |            120 |        56.35 |        1.98  |         0 |          0 |
| KL-GUARD |            100000 |            6608.11 |          1916.58 |        61.5 |            120 |        55.07 |        1.97  |         0 |          0 |

## Collapse and paired result

- CONTROL 100K mean yield `6072.489` kg/ha; full collapse `True`; pre-100K best drop `2129.110` kg/ha.
- KL-GUARD 100K mean yield `6608.113` kg/ha; full collapse `False`; pre-100K best drop `154.812` kg/ha.
- 100K yield improvement `KL-GUARD - CONTROL = 535.624` kg/ha.
- Material harm `False`; guard frozen `False`.
- Paired summary: `results/yc_ppo_original_seed0_control_vs_klguard_paired.csv`.

| branch   |   yield_25K |   yield_50K |   yield_75K |   yield_100K |   best_pre100_yield |   pre100_best_drop | full_collapse   |   I_100K |   N_100K |   approx_kl_75_100_mean |   approx_kl_75_100_median |   trigger_rate |   optimizer_step_fraction |   delta_yield_100K |   delta_drop |
|:---------|------------:|------------:|------------:|-------------:|--------------------:|-------------------:|:----------------|---------:|---------:|------------------------:|--------------------------:|---------------:|--------------------------:|-------------------:|-------------:|
| CONTROL  |     8201.6  |     6825.95 |     6140.8  |      6072.49 |             8201.6  |           2129.11  | True            |     45   |      160 |                0.000156 |                  0.000113 |       0        |                         1 |            535.624 |      -1974.3 |
| KL-GUARD |     6418.45 |     5884.91 |     6762.93 |      6608.11 |             6762.93 |            154.812 | False           |     61.5 |      120 |                8e-05    |                  5.9e-05  |       0.354467 |                         1 |            535.624 |      -1974.3 |

## Update-window description

- Window output: `results/yc_ppo_original_seed0_control_vs_klguard_update_windows.csv`.
- In 75–100K, CONTROL approx_kl mean/median `0.00015564/0.00011319` versus KL-GUARD `0.00007966/0.00005865`; clip_fraction mean/median `0.00015166/0.00000000` versus `0.00007849/0.00000000`.
- These are descriptive logged update metrics. Any reduction in update magnitude is not treated as proof that KL is the unique causal root of collapse.

## Historical seed0 consistency check

- Historical comparison output: `results/yc_ppo_original_seed0_historical_vs_new_control.csv`; source `results/yc_seed_instability_checkpoint_metrics.csv`.
- Relation classification: `exact-like`. This compares historical Original seed0 against the new CONTROL only; the primary paired comparator remains new CONTROL versus new KL-GUARD.
- Classification rule used here: `exact-like` requires all four yield, I and N absolute differences to be ≤1 in their native units; otherwise `phenotype-consistent` requires both trajectories to start above 7500 kg/ha and lose >1500 kg/ha by 100K; otherwise `nonreproduced`.

## Required answers

1. New CONTROL seed0 complete to 100K: `True`.
2. New KL-GUARD seed0 complete to 100K: `True`.
3. New CONTROL reproduces early-high/late-degraded phenotype: `True` (`exact-like`).
4. New CONTROL 100K yield/full-collapse: `6072.489` kg/ha / `True`.
5. KL-GUARD 100K yield/full-collapse: `6608.113` kg/ha / `False`.
6. 100K yield improvement: `535.624` kg/ha.
7. KL-GUARD triggered and not frozen: trigger rate `0.354467`, non-frozen `True`.
8. 75–100K update magnitude lowered: see paired descriptive window means/medians above; approx_kl mean delta (guard-control) `-0.00007597` and median delta `-0.00005453`.
9. Historical seed0 versus new CONTROL: `exact-like`.
10. Final allowed decision: `SEED0_KL_GUARD_NOT_SUPPORTED`.

## Stop boundary

No Original seed2, Augmented, other site, RNG expansion, KL-threshold tuning, PPO hyperparameter tuning, or new intervention was started by this task.

YC_PPO_ORIGINAL_SEED0_FIXED_KLGUARD_CROSSSEED_COMPLETE
