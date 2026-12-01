# 217YCA YCA/YC lowIC 十年六天气情景 PPO 实验记录

- 阶段：`2K smoke`；状态：`completed`。
- 新工作线；复用 054/042/032 的训练、奖励、安全约束和原始验证代码。
- 相对 055_00 的变化：训练集扩展为 60 个天气 episode；相对 217YCA 的最小修正是分层无放回循环采样。
- 为防 OOM，环境对象缓存上限为 2；采样器采用 60 情景分层无放回循环，每个完整循环中各情景恰好访问一次；奖励与动作评价保持不变。
- WP_ET 只接受 Summary.OUT/ETCP 精确回放；本阶段若尚未回放则明确标为 pending。

## 数据与代码 provenance

```json
{
  "task": "217YCA_yca_lowIC_10y_six_weather_simple_profit_aug_maskableppo",
  "reference_run": "055_00_yca_lowIC_expanded_action_maskableppo",
  "source_input_root": "DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual",
  "augmented_input_root": "DSSAT_auto_validation/yca_lowIC_weather_scenario_bank_217_v1_fixed_width",
  "source_manifest": "benchmark_results/217YCA_yca_lowIC_weather_scenario_bank_v1_fixed_width/217YCA_weather_scenario_manifest.csv",
  "train_source_years": [
    2004,
    2005,
    2006,
    2007,
    2008,
    2009,
    2010,
    2011,
    2012,
    2013
  ],
  "train_scenario_rows": 60,
  "train_variant_counts": {
    "early_dry": 10,
    "early_wet": 10,
    "late_dry": 10,
    "mid_dry": 10,
    "mid_wet": 10,
    "original": 10
  },
  "validation_original_years": [
    2014,
    2015,
    2016,
    2017,
    2018,
    2019,
    2020,
    2021,
    2022,
    2023
  ],
  "validation_hash_mismatch_rows": 0,
  "unique_training_target_wth": 60,
  "actions": {
    "irrigation_levels_mm": [
      0.0,
      15.0,
      30.0,
      45.0
    ],
    "nitrogen_levels_kg_ha": [
      0.0,
      40.0,
      80.0,
      120.0
    ]
  },
  "observation_contract": {
    "base": "046_02_raw_observation",
    "normalization_enabled": false,
    "weather_forecast_enabled": false
  },
  "reward_and_safety": "simple_profit_reward; safety inherited from 055_00/042_10 unchanged",
  "runtime_safety": {
    "environment_cache_limit": 2,
    "memory_warning_mb": 1536,
    "memory_stop_mb": 2048,
    "single_process_training": true,
    "device": "cpu",
    "scenario_sampler": "balanced_shuffled_cycle_without_replacement",
    "cycle_definition": "each 60-episode cycle visits every source_year_x_variant pair exactly once"
  },
  "code_sha256": {
    "src/run_sya_lowIC_binary_timing_maskableppo_042_10.py": "8ec856b4cadbb01a26de8fb87e681393f43916244c124f86a21368910679a16c",
    "src/run_five_site_half_split_stress_aware_maskableppo_batch_032_22.py": "b79e024168fdcae75edc193e747ca4de72a79d32b2965baf71c018b6456ef0b8",
    "src/run_all_year_direct_action_safe_ppo.py": "8fbd6f5a5d9772faa791b6d3ebb692249b0f7cf4f8513fab5e08190a74903074",
    "src/ppo_safe_rendering.py": "0714deea114c3fdb029baf1210a1a09e650f4418ef6aa52dfc9e90de2a4e15cd",
    "src/054_hla_lowIC_site_transfer/run_054_00_hla_lowIC_expanded_action_maskableppo.py": "707e7c2b4ea7f59fe10b1eee8406e090d803b5dfba958c937673ca37c3b549fa",
    "src/weather_scenario_bank_160.py": "d4acd414d4f887256c70a63c457f2e13cdf876304ad84b0a341a3dbc4e736477",
    "src/build_202HLA_hla_lowIC_weather_scenario_bank.py": "23cc71c3a45034aa94901ec0ae3d3bfee08566f626d26c25880aaa36abcc8797",
    "src/run_203HLA_hla_lowIC_10y_six_weather_aug_maskableppo.py": "49ab8926b7e8f2788d2f7c6c273bc28bfd5aa03ccfeeec061142c34826c55cd7",
    "src/run_204HLA_hla_lowIC_10y_six_weather_balanced_aug_maskableppo.py": "232aae9d74e893183aeb6bedcaf287608be62af1a9e02e467feccf5b54ae6b46",
    "src/build_217YCA_yca_lowIC_weather_scenario_bank_v1_fixed_width.py": "cc21f1f0c10a70f9e867725d8a03170754fda9c38e6e4529e9ed2c04df1304c5",
    "src/audit_217YCA_yca_lowIC_weather_physical_gate.py": "37e9afd654f6402c1b4e1bc726554a899d1ab6f3b261bbbec98e7e8e055b6225",
    "src/run_217YCA_yca_lowIC_10y_six_weather_simple_profit_aug_maskableppo.py": "34c724e0780986bd43887178081714a9bdd9f9466207fcd7e37e31652cd8deb9"
  },
  "issues": [],
  "next_step_allowed": true,
  "scenario_sampler": "balanced_shuffled_cycle_without_replacement",
  "sampler_change_from_217YCA": "with_replacement -> balanced shuffled cycle; reward/action evaluation unchanged",
  "station_mapping": {
    "station_code": "YCA",
    "site": "YC",
    "short_input_dir": "YC"
  },
  "paired_baseline_alias": "benchmark_results/217YCA_paired_baseline_055_00_alias/evaluation/055_00_checkpoint_validation_summary.csv",
  "paired_baseline_source": "benchmark_results/055_00_yca_lowIC_expanded_action_maskableppo/evaluation/055_00_checkpoint_validation_summary.csv",
  "required_physical_gate": "benchmark_results/217YCA_yca_lowIC_weather_physical_gate/217YCA_result.json",
  "physical_gate": {
    "all_six_scenarios_completed": true,
    "all_weather_log_rain_matches_wth_within_2mm": true,
    "all_scenarios_matured": true,
    "all_scenarios_positive_yield": true,
    "physical_yield_response_detected": true,
    "old_055_policy_action_response_detected": false,
    "allow_2k_smoke": true
  }
}
```

## 实际生效 PPO/奖励/安全配置

```json
{
  "seed": 0,
  "total_timesteps": 2000,
  "checkpoint_steps": [
    1000,
    2000
  ],
  "ppo": {
    "learning_rate": 0.0003,
    "gamma": 1.0,
    "gae_lambda": 1.0,
    "n_steps": 144,
    "batch_size": 144,
    "n_epochs": 5,
    "ent_coef": 0.01,
    "clip_range": 0.2,
    "net_arch": [
      64,
      64
    ]
  },
  "reward": {
    "reward_type": "harvest_project_simple_profit_scaled_0p001",
    "yield_coef": 1.0,
    "nitrogen_cost": 1.58,
    "water_cost": 1.1,
    "water_stress_relief_coef": 0.0,
    "nitrogen_stress_relief_coef": 0.0,
    "reward_scale": 0.001,
    "swfac_guardrail_process_penalty": {
      "enabled": true,
      "threshold": 0.05,
      "coef": 50.0,
      "formula": "coef * max(0, swfac_after_step - threshold) * reward_scale"
    }
  },
  "action_safety": {
    "enabled": true,
    "daily_irrigation_max": 45.0,
    "daily_n_max": 120.0,
    "season_irrigation_soft_limit": 240.0,
    "season_n_soft_limit": 250.0,
    "min_days_between_irrigation": 7,
    "min_days_between_fertilization": 7,
    "irrigation_allowed_dap_range": [
      1,
      120
    ],
    "fertilization_allowed_dap_range": [
      1,
      90
    ],
    "late_irrigation_reserve_mask": {
      "enabled": true,
      "dap_end": 90,
      "pre_late_cum_irrigation_cap_mm": 195.0,
      "reserved_for_after_dap90_mm": 45.0,
      "reason": "reserve at least one 45 mm irrigation opportunity after DAP90; do not force an exact irrigation day"
    }
  },
  "discrete_actions_after_203_patch": {
    "irrigation_levels_mm": [
      0.0,
      15.0,
      30.0,
      45.0
    ],
    "nitrogen_levels_kg_ha": [
      0.0,
      40.0,
      80.0,
      120.0
    ]
  },
  "reward_changed_by_203": false,
  "action_safety_changed_by_203": false,
  "observation_changed_by_203": false
}
```

## 训练情景覆盖与内存

```json
{
  "scenario_rows": 60,
  "covered_scenarios": 19,
  "coverage_ratio": 0.31666666666666665,
  "covered_source_years": 10,
  "covered_variants": 6,
  "min_episode_count": 0,
  "max_episode_count": 1,
  "total_episode_starts": 19
}
```

## 原始验证集 checkpoint 指标

|   checkpoint_step |   validation_years |   mean_final_grnwt |   std_final_grnwt |   mean_PFP_N |   mean_total_irrigation |   mean_total_n |   mean_reward |   mean_gap_yield_vs_four_max |   mean_gap_pfp_n_vs_four_max |   unique_full_action_signatures |   unique_total_irrigation |   unique_total_n |   mean_requested_noop_rate |   mean_positive_action_rows |   max_swfac |   max_nstres |   off_grid_rows | all_years_same_action_signature   | all_years_zero_management   |
|------------------:|-------------------:|-------------------:|------------------:|-------------:|------------------------:|---------------:|--------------:|-----------------------------:|-----------------------------:|--------------------------------:|--------------------------:|-----------------:|---------------------------:|----------------------------:|------------:|-------------:|----------------:|:----------------------------------|:----------------------------|
|              1000 |                 10 |            8176.7  |           1036.24 |      34.0696 |                     240 |            240 |       7.5335  |                     -26.8264 |                     0.977051 |                               2 |                         1 |                1 |                    0.91033 |                         9.1 |           0 |    0.0146757 |               0 | False                             | False                       |
|              2000 |                 10 |            6165.48 |           2249.28 |      30.8274 |                      60 |            200 |       5.78348 |                   -2038.05   |                    -2.26515  |                               1 |                         1 |                1 |                    0.96967 |                         3   |           1 |    0.0146757 |               0 | True                              | False                       |

## 与未增强 055_00 的相同步数配对比较

```json
{
  "new_task_id": "217YCA",
  "matched_checkpoint": 100000,
  "old_054_validation_rows": 10,
  "new_augmented_validation_rows": 0,
  "old_mean_final_grnwt": 6072.488906860352,
  "new_mean_final_grnwt": NaN,
  "delta_mean_final_grnwt": NaN,
  "old_mean_PFP_N": 37.953055667877194,
  "new_mean_PFP_N": NaN,
  "delta_mean_PFP_N": NaN,
  "old_mean_total_irrigation": 45.0,
  "new_mean_total_irrigation": NaN,
  "old_mean_total_n": 160.0,
  "new_mean_total_n": NaN,
  "common_checkpoint_comparison": [],
  "WP_ET_status": "pending exact Summary.OUT replay; never inferred from daily CSV"
}
```

## 技术门槛

```json
{
  "status_completed": true,
  "final_checkpoint": 2000,
  "observed_validation_rows": 10,
  "expected_validation_rows": 10,
  "training_metric_update_rows": 14,
  "training_scenarios_covered": 19,
  "training_scenario_coverage_ratio": 0.31666666666666665,
  "all_six_variant_types_seen": true,
  "all_ten_source_years_seen": true,
  "peak_rss_mb": 394.0703125,
  "memory_warning_exceeded": false,
  "memory_stop_exceeded": false,
  "final_actions_on_grid": true,
  "final_not_all_zero_management": true,
  "final_unique_action_signatures": 1,
  "next_step_allowed": true
}
```

## 204YCA sampler 决策

217YCA 的 uniform random with replacement 在 2K 仅覆盖 13/60 情景、6/10 源年、5/6 变体，因此未进入长训练。204YCA 不改奖励，先修正数据使用率：每个 60-episode cycle 对每个 source_year×variant 恰好访问一次，cycle 内顺序由 seed 打乱。

## 217YCA 简单奖励定义

- 终点奖励：`grain_yield - 1.1*irrigation_mm - 1.58*nitrogen_kg_ha`，统一乘 `0.001`。
- 水分胁迫奖励和氮胁迫奖励均为 0；天气增强只作用于训练集 RAIN。
- 动作网格仍为 16 个联合动作；本轮只完成 2K smoke，不自动启动正式训练。

