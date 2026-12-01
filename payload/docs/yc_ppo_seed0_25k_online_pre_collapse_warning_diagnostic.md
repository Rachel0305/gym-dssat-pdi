# YC PPO seed0@25K online pre-collapse warning diagnostic

## Status

- Primary decision: `ONLINE_WARNING_NOT_DISCRIMINATIVE`.
- `CONDITIONAL_GUARD_IMPLEMENT_NEXT = NO`.
- This is a read-only trigger-candidate diagnostic. No PPO training, 026 rerun, KL-threshold tuning, conditional guard implementation, new CRNG, seed2, Augmented, or site expansion was run.
- `YC_PPO_ONLINE_PRECOLLAPSE_WARNING_DIAGNOSTIC_COMPLETE`

## Design boundary

- Primary discovery uses only CRNG1/2/3 CONTROL metrics. KL-GUARD data are not used to define any candidate threshold.
- Performance checkpoints are post hoc anchors only: CRNG2 first observed drop is 35K and final collapse endpoint is 100K; yield is not an input to any trigger.
- The primary rolling scheme is fixed at 10 PPO updates with persistence 2. Window 5/20 and persistence 1/3 are sensitivity outputs only.

## 1. Online metric availability

| metric               | available_timing         | available_before_next_rollout   | depends_on_future_data   | classification   | source_path                                                                            | source_lines     |
|:---------------------|:-------------------------|:--------------------------------|:-------------------------|:-----------------|:---------------------------------------------------------------------------------------|:-----------------|
| approx_kl            | after current PPO update | yes                             | no                       | ONLINE_AVAILABLE | /home/gymusr/.local/lib/python3.10/site-packages/sb3_contrib/ppo_mask/ppo_mask.py      | 388-395; 415-424 |
| clip_fraction        | after current PPO update | yes                             | no                       | ONLINE_AVAILABLE | /home/gymusr/.local/lib/python3.10/site-packages/sb3_contrib/ppo_mask/ppo_mask.py      | 359-362; 415-424 |
| entropy_loss         | after current PPO update | yes                             | no                       | ONLINE_AVAILABLE | /home/gymusr/.local/lib/python3.10/site-packages/sb3_contrib/ppo_mask/ppo_mask.py      | 377-384; 415-424 |
| policy_gradient_loss | after current PPO update | yes                             | no                       | ONLINE_AVAILABLE | /home/gymusr/.local/lib/python3.10/site-packages/sb3_contrib/ppo_mask/ppo_mask.py      | 354-360; 415-424 |
| value_loss           | after current PPO update | yes                             | no                       | ONLINE_AVAILABLE | /home/gymusr/.local/lib/python3.10/site-packages/sb3_contrib/ppo_mask/ppo_mask.py      | 373-375; 415-424 |
| explained_variance   | after current PPO update | yes                             | no                       | ONLINE_AVAILABLE | /home/gymusr/.local/lib/python3.10/site-packages/sb3_contrib/ppo_mask/ppo_mask.py      | 413-424          |
| learning_rate        | current PPO update       | yes                             | no                       | ONLINE_AVAILABLE | /opt/gym_dssat_pdi/lib/python3.10/site-packages/stable_baselines3/common/base_class.py | 287-301          |
| clip_range           | current PPO update       | yes                             | no                       | ONLINE_AVAILABLE | /home/gymusr/.local/lib/python3.10/site-packages/sb3_contrib/ppo_mask/ppo_mask.py      | 315-318; 423-424 |

All eight requested diagnostics are classified `ONLINE_AVAILABLE`: they are produced inside the current `MaskablePPO.train()` update and logged before `MaskablePPO.learn()` begins the next rollout. They do not require future validation, future checkpoints, or future rollouts. Source paths and line ranges are in the availability CSV.

## 2. CONTROL per-update timeline and baseline

- The per-update timeline contains 520 rows per CONTROL CRNG, preserving global_step and update_index; it is written separately as the required CSV.
- Each baseline uses that trajectory's first 10 complete updates after 25K only. No full-trajectory mean/SD and no future collapse interval were used.
| CRNG   | metric             |      median |         mad |        mean |          sd |
|:-------|:-------------------|------------:|------------:|------------:|------------:|
| CRNG1  | explained_variance | 0.709138    | 0.147995    | 0.421478    | 0.526075    |
| CRNG1  | value_loss         | 0.0316721   | 0.023917    | 0.0836718   | 0.16469     |
| CRNG1  | approx_kl          | 5.87853e-05 | 1.42525e-05 | 7.84446e-05 | 4.90394e-05 |
| CRNG2  | explained_variance | 0.491025    | 0.300132    | 0.412852    | 0.403568    |
| CRNG2  | value_loss         | 0.0239723   | 0.00829326  | 0.0990906   | 0.209083    |
| CRNG2  | approx_kl          | 3.06177e-05 | 2.25074e-05 | 5.14668e-05 | 4.90135e-05 |
| CRNG3  | explained_variance | 0.317935    | 0.370188    | 0.234996    | 0.431151    |
| CRNG3  | value_loss         | 0.0305605   | 0.0185667   | 0.0952737   | 0.125046    |
| CRNG3  | approx_kl          | 2.13209e-05 | 1.58815e-05 | 3.56255e-05 | 3.10486e-05 |

## 3. Primary trigger evaluation

| trigger_name   | CRNG1_first_trigger_step   |   CRNG2_first_trigger_step | CRNG3_first_trigger_step   |   CRNG2_lead_vs_35K |   CRNG2_lead_vs_100K |   false_positive_count_on_CRNG1_CRNG3 |   trigger_count_CRNG1 |   trigger_count_CRNG2 |   trigger_count_CRNG3 | classification     |
|:---------------|:---------------------------|---------------------------:|:---------------------------|--------------------:|---------------------:|--------------------------------------:|----------------------:|----------------------:|----------------------:|:-------------------|
| A1             | no trigger                 |                      83176 | no trigger                 |              -48176 |                16824 |                                     0 |                     0 |                    31 |                     0 | NON_DISCRIMINATIVE |
| A2             | 28600.0                    |                      88792 | no trigger                 |              -53792 |                11208 |                                     1 |                    11 |                     6 |                     0 | NON_DISCRIMINATIVE |
| A3             | 27880.0                    |                      43432 | 30616.0                    |               -8432 |                56568 |                                     2 |                    19 |                   115 |                     6 | NON_DISCRIMINATIVE |
| A4             | no trigger                 |                      88792 | no trigger                 |              -53792 |                11208 |                                     0 |                     0 |                     1 |                     0 | NON_DISCRIMINATIVE |
| B1             | 33496.0                    |                      31480 | 64456.0                    |                3520 |                68520 |                                     2 |                    64 |                   155 |                    47 | NON_DISCRIMINATIVE |
| B2             | 33352.0                    |                      27304 | 27304.0                    |                7696 |                72696 |                                     2 |                    95 |                   235 |                   159 | NON_DISCRIMINATIVE |
| B3             | 26728.0                    |                      26728 | 26728.0                    |                8272 |                73272 |                                     2 |                   420 |                   489 |                   454 | NON_DISCRIMINATIVE |
| C1             | no trigger                 |                      43432 | 30616.0                    |               -8432 |                56568 |                                     1 |                     0 |                    23 |                     2 | NON_DISCRIMINATIVE |
| C2             | no trigger                 |                      43432 | 30616.0                    |               -8432 |                56568 |                                     1 |                     0 |                    24 |                     2 | NON_DISCRIMINATIVE |

- `trigger_count` is the number of rolling evaluation points in the persistent state after the required consecutive run; `trigger_event_count` is the number of entries into that state. This definition is fixed for all candidates.
- Primary strict candidates: `none`.
- Primary late-but-discriminative candidates: `none`.

## 4. CRNG2 warning timeline

|   anchor_target_step |   global_step |   rolling_explained_variance |   rolling_value_loss |   rolling_approx_kl | earliest_strict_warning_active   | earliest_late_warning_active   |
|---------------------:|--------------:|-----------------------------:|---------------------:|--------------------:|:---------------------------------|:-------------------------------|
|                35000 |         34936 |                     0.480558 |            0.0139091 |         0.000137099 | False                            | False                          |
|                50000 |         49912 |                     0.442954 |            0.0363282 |         0.000205251 | False                            | False                          |
|                75000 |         74968 |                     0.119723 |            0.0705477 |         2.72263e-05 | False                            | False                          |
|               100000 |         99880 |                     0.200519 |            0.0114422 |         3.41919e-05 | False                            | False                          |

The full CRNG2 per-update warning state, including A/B/C family states and persistence states, is in the required warning-timeline CSV. These warning states are computed without validation yield; anchor yield is used only for lead-time interpretation.

## 5. CRNG1/3 false-positive audit

| continuation_rng   | trigger_name   | triggered_yes_no   | first_trigger_step   |   trigger_count_persistent_points | false_positive_interpretation                                       |
|:-------------------|:---------------|:-------------------|:---------------------|----------------------------------:|:--------------------------------------------------------------------|
| CRNG1              | A1             | False              | no trigger           |                                 0 | no primary-persistence trigger                                      |
| CRNG3              | A1             | False              | no trigger           |                                 0 | no primary-persistence trigger                                      |
| CRNG1              | A2             | True               | 28600.0              |                                11 | candidate fires on a trajectory whose 100K CONTROL remains retained |
| CRNG3              | A2             | False              | no trigger           |                                 0 | no primary-persistence trigger                                      |
| CRNG1              | A3             | True               | 27880.0              |                                19 | candidate fires on a trajectory whose 100K CONTROL remains retained |
| CRNG3              | A3             | True               | 30616.0              |                                 6 | candidate fires on a trajectory whose 100K CONTROL remains retained |
| CRNG1              | A4             | False              | no trigger           |                                 0 | no primary-persistence trigger                                      |
| CRNG3              | A4             | False              | no trigger           |                                 0 | no primary-persistence trigger                                      |
| CRNG1              | B1             | True               | 33496.0              |                                64 | candidate fires on a trajectory whose 100K CONTROL remains retained |
| CRNG3              | B1             | True               | 64456.0              |                                47 | candidate fires on a trajectory whose 100K CONTROL remains retained |
| CRNG1              | B2             | True               | 33352.0              |                                95 | candidate fires on a trajectory whose 100K CONTROL remains retained |
| CRNG3              | B2             | True               | 27304.0              |                               159 | candidate fires on a trajectory whose 100K CONTROL remains retained |
| CRNG1              | B3             | True               | 26728.0              |                               420 | candidate fires on a trajectory whose 100K CONTROL remains retained |
| CRNG3              | B3             | True               | 26728.0              |                               454 | candidate fires on a trajectory whose 100K CONTROL remains retained |
| CRNG1              | C1             | False              | no trigger           |                                 0 | no primary-persistence trigger                                      |
| CRNG3              | C1             | True               | 30616.0              |                                 2 | candidate fires on a trajectory whose 100K CONTROL remains retained |
| CRNG1              | C2             | False              | no trigger           |                                 0 | no primary-persistence trigger                                      |
| CRNG3              | C2             | True               | 30616.0              |                                 2 | candidate fires on a trajectory whose 100K CONTROL remains retained |

A candidate firing on CRNG1 or CRNG3 is counted as a false positive for this screen because both CONTROL endpoints are retained. This does not claim the trajectories were perfectly healthy at every update; it records the conflict with the desired discrimination target.

## 6. Sensitivity checks

| trigger_name   |   rolling_window |   persistence | CRNG1_first_trigger_step   |   CRNG2_first_trigger_step | CRNG3_first_trigger_step   |   false_positive_count_on_CRNG1_CRNG3 | classification                  |
|:---------------|-----------------:|--------------:|:---------------------------|---------------------------:|:---------------------------|--------------------------------------:|:--------------------------------|
| C1             |               20 |             1 | no trigger                 |                      44296 | no trigger                 |                                     0 | LATE_BUT_DISCRIMINATIVE_WARNING |
| C1             |               20 |             2 | no trigger                 |                      44440 | no trigger                 |                                     0 | LATE_BUT_DISCRIMINATIVE_WARNING |
| C1             |               20 |             3 | no trigger                 |                      44584 | no trigger                 |                                     0 | LATE_BUT_DISCRIMINATIVE_WARNING |
| C2             |               20 |             1 | no trigger                 |                      44296 | no trigger                 |                                     0 | LATE_BUT_DISCRIMINATIVE_WARNING |
| C2             |               20 |             2 | no trigger                 |                      44440 | no trigger                 |                                     0 | LATE_BUT_DISCRIMINATIVE_WARNING |
| C2             |               20 |             3 | no trigger                 |                      44584 | no trigger                 |                                     0 | LATE_BUT_DISCRIMINATIVE_WARNING |

- Sensitivity-only late-but-discriminative rows occur for C1/window20/persistence1 (CRNG2 first step 44296), C1/window20/persistence2 (CRNG2 first step 44440), C1/window20/persistence3 (CRNG2 first step 44584), C2/window20/persistence1 (CRNG2 first step 44296), C2/window20/persistence2 (CRNG2 first step 44440), C2/window20/persistence3 (CRNG2 first step 44584); none is the frozen primary window=10/persistence=2 result, so this sensitivity finding is not robust enough to change the primary decision.
Sensitivity results are reported, not searched or used to select a prettier threshold. The primary decision remains the fixed 10-update/persistence-2 row. The full 5/10/20 × persistence-1/2/3 matrix is in the evaluation CSV.

## 7. Descriptive change-point aid

| continuation_rng   | metric             |   first_sustained_direction_step |   max_abs_rolling_slope |
|:-------------------|:-------------------|---------------------------------:|------------------------:|
| CRNG1              | approx_kl          |                            28312 |             6.39725e-05 |
| CRNG1              | explained_variance |                            28024 |             0.128345    |
| CRNG1              | value_loss         |                            27448 |             0.0525025   |
| CRNG2              | approx_kl          |                            26872 |             0.000120241 |
| CRNG2              | explained_variance |                            28600 |             2.02817     |
| CRNG2              | value_loss         |                            28600 |             0.347239    |
| CRNG3              | approx_kl          |                            26872 |             6.98955e-05 |
| CRNG3              | explained_variance |                            27736 |             0.150223    |
| CRNG3              | value_loss         |                            29752 |             0.0525874   |

The change-point CSV contains rolling slopes and centered CUSUM values for explained_variance, value_loss, and approx_kl. These are descriptive aids only and did not define the primary warning candidates.

## 8. Interpretation

- CRNG2 is identifiable as a dangerous trajectory only partially early: its strongest separation from CRNG1/3 appears through the combination of rising value_loss, falling explained_variance, and higher approx_kl/clip_fraction in the 35–75K region. Whether that is early enough depends on the candidate; no candidate is allowed to use the observed yield drop.
- A discriminative candidate, if present above, can motivate a future conditional intervention aimed at preventing further deterioration. It cannot establish that the intervention would succeed, nor can it prevent a first observed drop unless the trigger is strictly before 35K.
- Primary trigger discovery used CONTROL only; sensitivity settings are descriptive robustness checks, not selection criteria.

## Final answers

1. Truly online diagnostics: all eight requested metrics are `ONLINE_AVAILABLE` after the current PPO update and before the next rollout.
2. CRNG2 earliest sustainable anomaly under the primary screen: The earliest primary CRNG2 persistent trigger is B3 at global_step 26728; it is not discriminative because the CRNG1/3 false-positive count is 2.
3. Before 35K: no valid strict warning; candidates that fire before 35K also fire on CRNG1/3 and therefore fail the zero-false-positive criterion.
4. Before 75K/100K: no primary late-but-discriminative warning; sensitivity-only window=20 rows are recorded above and do not override the primary result.
5. CRNG1/3 same trigger: the primary table and false-positive audit give the exact first-trigger steps and counts.
6. Most discriminative predefined candidate: none under the frozen primary window=10/persistence=2 scheme.
7. Primary rolling=10/persistence=2: the primary table above.
8. Sensitivity 5/20 and persistence 1/3: the sensitivity-only table above and the complete evaluation CSV; window=20 C1/C2 are late-but-discriminative, but this is not stable under the primary window=10 setting.
9. `STRICT_PREWARNING`: `False`.
10. `LATE_BUT_DISCRIMINATIVE_WARNING`: `False`.
11. `CONDITIONAL_GUARD_IMPLEMENT_NEXT = NO`; this is a candidate-direction decision only.
12. `ONLINE_WARNING_NOT_DISCRIMINATIVE`.

## Stop boundary

No conditional guard was implemented. No PPO/MaskablePPO source was modified, no training was run, and no automatic trigger search or threshold tuning was performed.

YC_PPO_ONLINE_PRECOLLAPSE_WARNING_DIAGNOSTIC_COMPLETE
