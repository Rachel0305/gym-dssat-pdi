# YC PPO slide-1 presentation data audit

## Status

- `YC_PPO_SLIDE1_PRESENTATION_DATA_READY`
- This is a presentation-data整理 task only: no training, validation rerun, DSSAT rerun, code-logic change, threshold tuning, mechanism analysis, plot, or PPT was performed.
- Formal held-out deterministic masked validation coverage: `2014-2023` for all six runs; all six runs have all four requested checkpoints: `True`.
- Main trajectory CSV row count: `24` = 6 runs × 4 checkpoints; complete: `True`.

## Source selection and duplicate audit

| run | selected source file | validation years | status |
|---|---|---|---|
| Original_s0 | `benchmark_results/025_yc_ppo_original_seed0_fixed_klguard_crossseed/control/validation_by_year.csv` | 2014-2023 | PASS |
| Original_s1 | `benchmark_results/222YCA_O1_yc_v1_original_seed1/evaluation/222YCA_O1_checkpoint_validation_summary.csv` | 2014-2023 | PASS |
| Original_s2 | `benchmark_results/222YCA_O2_yc_v1_original_seed2/evaluation/222YCA_O2_checkpoint_validation_summary.csv` | 2014-2023 | PASS |
| Augmented_s0 | `benchmark_results/221YCA_yc_ppo_domain_augmentation/evaluation/221YCA_checkpoint_validation_summary.csv` | 2014-2023 | PASS |
| Augmented_s1 | `benchmark_results/222YCA_A1_yc_v1_augmented_seed1/evaluation/222YCA_A1_checkpoint_validation_summary.csv` | 2014-2023 | PASS |
| Augmented_s2 | `benchmark_results/222YCA_A2_yc_v1_augmented_seed2/evaluation/222YCA_A2_checkpoint_validation_summary.csv` | 2014-2023 | PASS |

The selected files are the run-specific formal checkpoint summaries (or the adopted 025 CONTROL validation file for Original_s0). Same-run normalized 042_10/032_22 summaries were checked where present; values were not averaged.
- Original_s1: benchmark_results/222YCA_O1_yc_v1_original_seed1/evaluation/042_10_checkpoint_validation_summary.csv: identical checkpoint means; not averaged
- Original_s1: benchmark_results/222YCA_O1_yc_v1_original_seed1/evaluation/032_22_checkpoint_validation_summary.csv: identical checkpoint means; not averaged
- Original_s2: benchmark_results/222YCA_O2_yc_v1_original_seed2/evaluation/042_10_checkpoint_validation_summary.csv: identical checkpoint means; not averaged
- Original_s2: benchmark_results/222YCA_O2_yc_v1_original_seed2/evaluation/032_22_checkpoint_validation_summary.csv: identical checkpoint means; not averaged
- Augmented_s0: benchmark_results/221YCA_yc_ppo_domain_augmentation/evaluation/042_10_checkpoint_validation_summary.csv: identical checkpoint means; not averaged
- Augmented_s0: benchmark_results/221YCA_yc_ppo_domain_augmentation/evaluation/032_22_checkpoint_validation_summary.csv: identical checkpoint means; not averaged
- Augmented_s1: benchmark_results/222YCA_A1_yc_v1_augmented_seed1/evaluation/042_10_checkpoint_validation_summary.csv: identical checkpoint means; not averaged
- Augmented_s1: benchmark_results/222YCA_A1_yc_v1_augmented_seed1/evaluation/032_22_checkpoint_validation_summary.csv: identical checkpoint means; not averaged
- Augmented_s2: benchmark_results/222YCA_A2_yc_v1_augmented_seed2/evaluation/042_10_checkpoint_validation_summary.csv: identical checkpoint means; not averaged
- Augmented_s2: benchmark_results/222YCA_A2_yc_v1_augmented_seed2/evaluation/032_22_checkpoint_validation_summary.csv: identical checkpoint means; not averaged

No numeric source conflict or missing checkpoint was found. The 026 CRNG continuation summaries were not substituted for Original_s0 because they are continuation-RNG diagnostic branches, not a duplicate of the adopted 025 Original_s0 run.

## Main trajectory table (kg/ha)

| run          |     25K |     50K |     75K |    100K | best           | class              |
|:-------------|--------:|--------:|--------:|--------:|:---------------|:-------------------|
| Original_s0  | 8201.6  | 6825.95 | 6140.8  | 6072.49 | 25K / 8201.599 | LEARNED_THEN_LOST  |
| Original_s1  | 8202.21 | 8203.17 | 8202.78 | 5348.29 | 50K / 8203.169 | LEARNED_THEN_LOST  |
| Original_s2  | 8202.37 | 8202.4  | 8200.79 | 8200.79 | 50K / 8202.400 | RETAINED_HIGH      |
| Augmented_s0 | 8202.93 | 8144.45 | 8202.06 | 8199.74 | 25K / 8202.935 | RETAINED_HIGH      |
| Augmented_s1 | 6916.2  | 6822.67 | 6823.6  | 6024.6  | 25K / 6916.204 | NEVER_REACHED_HIGH |
| Augmented_s2 | 8073.55 | 8202.95 | 6911.5  | 7004.63 | 50K / 8202.951 | LEARNED_THEN_LOST  |

The fixed descriptive display threshold is `HIGH_YIELD_THRESHOLD = 8000 kg/ha`; it is not a new scientific collapse criterion.

## Run classification

| run_label    | variant   |   seed |   best_checkpoint_k |   best_yield_kg_ha |   final_100k_yield_kg_ha | ever_high_yield   | final_high_yield   | learned_then_lost   | never_reached_high   | retained_high   |   drop_best_to_100k_kg_ha | retention_class    |
|:-------------|:----------|-------:|--------------------:|-------------------:|-------------------------:|:------------------|:-------------------|:--------------------|:---------------------|:----------------|--------------------------:|:-------------------|
| Original_s0  | Original  |      0 |                  25 |            8201.6  |                  6072.49 | True              | False              | True                | False                | False           |                2129.11    | LEARNED_THEN_LOST  |
| Original_s1  | Original  |      1 |                  50 |            8203.17 |                  5348.29 | True              | False              | True                | False                | False           |                2854.88    | LEARNED_THEN_LOST  |
| Original_s2  | Original  |      2 |                  50 |            8202.4  |                  8200.79 | True              | True               | False               | False                | True            |                   1.60803 | RETAINED_HIGH      |
| Augmented_s0 | Augmented |      0 |                  25 |            8202.93 |                  8199.74 | True              | True               | False               | False                | True            |                   3.19904 | RETAINED_HIGH      |
| Augmented_s1 | Augmented |      1 |                  25 |            6916.2  |                  6024.6  | False             | False              | False               | True                 | False           |                 891.603   | NEVER_REACHED_HIGH |
| Augmented_s2 | Augmented |      2 |                  50 |            8202.95 |                  7004.63 | True              | False              | True                | False                | False           |                1198.33    | LEARNED_THEN_LOST  |

- `runs_ever_high_yield = 5`.
- `runs_retained_high_at_100k = 2`.
- `runs_learned_then_lost = 3`.
- `runs_never_reached_high = 1`.

## Historical-shape sanity check

- `Augmented_s0`: matches: 100K remains 8199.736 kg/ha.
- `Augmented_s1`: matches: never reaches 8000 kg/ha; maximum is 6916.204 kg/ha.
- `Augmented_s2`: matches: 50K reaches 8202.951 kg/ha, then 100K is 7004.626 kg/ha.
- `Original_s0`: matches: 25K is 8201.599 kg/ha and 100K is 6072.489 kg/ha.
- `Original_s1`: matches: 75K is 8202.778 kg/ha and 100K is 5348.288 kg/ha.
- `Original_s2`: matches: all four checkpoints remain near 8200 kg/ha.

## Slide-1 key numbers

| metric                     |   value | unit   | source_file                                                                                            | notes                                 |
|:---------------------------|--------:|:-------|:-------------------------------------------------------------------------------------------------------|:--------------------------------------|
| total_runs                 |    6    | count  | derived from run summary                                                                               | 6 required runs                       |
| runs_ever_high_yield       |    5    | count  | run summary                                                                                            | best yield >= 8000 kg/ha              |
| runs_retained_high_at_100k |    2    | count  | run summary                                                                                            | ever high and 100K yield >= threshold |
| runs_learned_then_lost     |    3    | count  | run summary                                                                                            | ever high and 100K yield < threshold  |
| runs_never_reached_high    |    1    | count  | run summary                                                                                            | best yield < threshold                |
| min_100k_yield             | 5348.29 | kg/ha  | run summary                                                                                            | among six PPO runs                    |
| max_100k_yield             | 8200.79 | kg/ha  | run summary                                                                                            | among six PPO runs                    |
| mean_100k_yield_original   | 6540.52 | kg/ha  | run summary                                                                                            | Original s0/s1/s2                     |
| mean_100k_yield_augmented  | 7076.32 | kg/ha  | run summary                                                                                            | Augmented s0/s1/s2                    |
| expert_mean_yield_kg_ha    | 8200.55 | kg/ha  | benchmark_results/055_02_yca_lowIC_four_baselines_static_level1/evaluation/055_02_baseline_summary.csv | formal YCA/YC lowIC Expert, 2014-2023 |
| expert_mean_I_mm           |  211    | mm     | benchmark_results/055_02_yca_lowIC_four_baselines_static_level1/evaluation/055_02_baseline_summary.csv | formal YCA/YC lowIC Expert, 2014-2023 |
| expert_mean_N_kg_ha        |  245    | kg/ha  | benchmark_results/055_02_yca_lowIC_four_baselines_static_level1/evaluation/055_02_baseline_summary.csv | formal YCA/YC lowIC Expert, 2014-2023 |

Formal Expert baseline: yield `8200.555` kg/ha, irrigation `211.000` mm, N `245.000` kg/ha; source `benchmark_results/055_02_yca_lowIC_four_baselines_static_level1/evaluation/055_02_baseline_summary.csv`; validation `2014-2023`; status `PASS`.

## Required answers

1. Six runs all have formal 25K/50K/75K/100K held-out validation: **YES**; all use deterministic masked validation over 2014–2023.
2. Main trajectory CSV is complete: **YES, 24 rows**.
3. Exact yield trajectories are printed in the main table above and stored in the long-format CSV.
4. Runs ever reaching >=8000 kg/ha: **5/6**.
5. Runs still >=8000 kg/ha at 100K: **2/6**.
6. `LEARNED_THEN_LOST`: **3/6**.
7. 100K yield min/max: **5348.288 / 8200.792 kg/ha**.
8. Expert baseline: **yield=8200.555 kg/ha, I=211.000 mm, N=245.000 kg/ha** from the formal source above; it was not hand-filled.
9. Source conflict or missing checkpoint: **NO**; duplicate summaries were checked and no averaging was performed.
10. CSV for the first-page main trajectory plot: **`results/presentation_yc_ppo_6run_checkpoint_trajectories.csv`**.

## Output files

- `results/presentation_yc_ppo_6run_checkpoint_trajectories.csv`
- `results/presentation_yc_ppo_6run_run_summary.csv`
- `results/presentation_yc_ppo_6run_slide1_key_numbers.csv`
- `results/presentation_yc_ppo_6run_best_vs_final.csv`

YC_PPO_SLIDE1_PRESENTATION_DATA_READY
