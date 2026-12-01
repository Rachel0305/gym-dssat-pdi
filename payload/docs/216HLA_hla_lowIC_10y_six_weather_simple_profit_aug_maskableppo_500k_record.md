# 216HLA HLA lowIC 十年六天气情景 PPO 实验记录

- 阶段：`500K paired exploration`；状态：`failed`。
- 新工作线；复用 054/042/032 的训练、奖励、安全约束和原始验证代码。
- 相对 054_00 的变化：训练集扩展为 60 个天气 episode；相对 203HLA 的最小修正是分层无放回循环采样。
- 为防 OOM，环境对象缓存上限为 2；采样器采用 60 情景分层无放回循环，每个完整循环中各情景恰好访问一次；奖励与动作评价保持不变。
- WP_ET 只接受 Summary.OUT/ETCP 精确回放；本阶段若尚未回放则明确标为 pending。

## 数据与代码 provenance

```json
{
  "task": "216HLA_hla_lowIC_10y_six_weather_simple_profit_aug_maskableppo_500k",
  "reference_run": "054_00_hla_lowIC_expanded_action_maskableppo",
  "source_input_root": "DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual",
  "augmented_input_root": "DSSAT_auto_validation/hla_lowIC_weather_scenario_bank_208_v2_fixed_width",
  "source_manifest": "benchmark_results/208HLA_hla_lowIC_weather_scenario_bank_v2_fixed_width/208HLA_weather_scenario_manifest.csv",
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
  "reward_and_safety": "simple_profit_reward_only; safety inherited from 054_00",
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
    "src/build_208HLA_hla_lowIC_weather_scenario_bank_v2_fixed_width.py": "38779ddc16092572221a5edeed9cda4f9fa9ced90f1bbb0177b24329922d9820",
    "src/audit_209HLA_hla_lowIC_v2_weather_physical_gate.py": "b1cccf2506b3576ecb54afd0c850d744e9be7816257d8964324d67429eed195a",
    "src/finalize_209HLA_hla_lowIC_v2_weather_physical_gate.py": "c199eb01484254bfabc067652d9f153d4060f1c8e0cf35900b0ec47fd2e9b5ef",
    "src/run_210HLA_hla_lowIC_10y_six_weather_fixed_width_balanced_maskableppo.py": "e5817c65a95052807c36e603d2023a7325af64dbe2997ecd54ae7906e4d1722b",
    "src/run_216HLA_hla_lowIC_10y_six_weather_simple_profit_aug_maskableppo_500k.py": "ea875952e304b5496afe4e651d7697f7ed954b49b77bfb5f86d21c6807599552",
    "configs/216HLA_hla_lowIC_10y_six_weather_simple_profit_aug_maskableppo_500k.json": "984060828cd6253079a39660fe42c82861660ac34df3d3aad4d88957696dbb70",
    "prompts/2026-09-03_hla_simple_profit_weather_augmentation_500k.md": "e33453267698543e6015a4ba5c432cd8dbe5e58fcf993c06ed458ec97805fcbf"
  },
  "issues": [],
  "next_step_allowed": true,
  "scenario_sampler": "balanced_shuffled_cycle_without_replacement",
  "sampler_change_from_203HLA": "with_replacement -> balanced shuffled cycle; reward/action evaluation unchanged",
  "required_physical_gate": "benchmark_results/209HLA_hla_lowIC_v2_weather_physical_gate/209HLA_result.json",
  "physical_gate": {
    "all_six_scenarios_completed": true,
    "all_weather_log_rain_matches_wth_within_2mm": true,
    "all_scenarios_matured": true,
    "all_scenarios_positive_yield": true,
    "physical_yield_response_detected": true,
    "old_10k_policy_action_response_detected": false,
    "allow_2k_smoke": true
  },
  "wth_data_line_contract": "DATE(7)+SRAD/TMAX/TMIN/RAIN(6 each)=31 chars",
  "invalid_v1_run_is_diagnostic_only": "204HLA"
}
```

## 实际生效 PPO/奖励/安全配置

```json
{
  "seed": 0,
  "total_timesteps": 500000,
  "checkpoint_steps": [
    2000,
    5000,
    10000,
    25000,
    50000,
    100000,
    150000,
    200000,
    300000,
    400000,
    500000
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
{}
```

## 原始验证集 checkpoint 指标

尚无验证结果。

## 与未增强 054_00 的相同步数配对比较

```json
{
  "WP_ET_status": "not evaluated because training failed"
}
```

## 技术门槛

```json
{
  "status_completed": false
}
```

## Error

```text
Traceback (most recent call last):
  File "/workspace/src/run_203HLA_hla_lowIC_10y_six_weather_aug_maskableppo.py", line 806, in run
    engine.run_training(
  File "/workspace/src/run_sya_lowIC_binary_timing_maskableppo_042_10.py", line 332, in run_training
    add_04210_summaries(out, suffix)
  File "/workspace/src/run_sya_lowIC_binary_timing_maskableppo_042_10.py", line 175, in add_04210_summaries
    eval_df = pd.read_csv(eval_path, keep_default_na=False)
  File "/opt/gym_dssat_pdi/lib/python3.10/site-packages/pandas/io/parsers/readers.py", line 1026, in read_csv
    return _read(filepath_or_buffer, kwds)
  File "/opt/gym_dssat_pdi/lib/python3.10/site-packages/pandas/io/parsers/readers.py", line 620, in _read
    parser = TextFileReader(filepath_or_buffer, **kwds)
  File "/opt/gym_dssat_pdi/lib/python3.10/site-packages/pandas/io/parsers/readers.py", line 1620, in __init__
    self._engine = self._make_engine(f, self.engine)
  File "/opt/gym_dssat_pdi/lib/python3.10/site-packages/pandas/io/parsers/readers.py", line 1898, in _make_engine
    return mapping[engine](f, **self.options)
  File "/opt/gym_dssat_pdi/lib/python3.10/site-packages/pandas/io/parsers/c_parser_wrapper.py", line 93, in __init__
    self._reader = parsers.TextReader(src, **kwds)
  File "pandas/_libs/parsers.pyx", line 581, in pandas._libs.parsers.TextReader.__cinit__
pandas.errors.EmptyDataError: No columns to parse from file

```

## 204HLA sampler 决策

203HLA 的 uniform random with replacement 在 2K 仅覆盖 13/60 情景、6/10 源年、5/6 变体，因此未进入长训练。204HLA 不改奖励，先修正数据使用率：每个 60-episode cycle 对每个 source_year×variant 恰好访问一次，cycle 内顺序由 seed 打乱。

## 210HLA v2 fixed-width 数据修复

- 204HLA/v1 的 WTH 天气列宽为 7，破坏 DSSAT 固定列读取；该 100K 只作为负面诊断，不作为有效增强比较。
- 210HLA 使用 208HLA v2：数据行严格为 31 字符，50 个增强情景映射到 1950--1999。
- 209HLA 在训练前验证六情景均正常成熟、日志降雨与 WTH 相差不超过 2 mm，并产生非零物理产量响应。
- PPO、reward、动作、mask、观测、seed、训练/验证年份和分层无放回采样器均保持不变。

## 216HLA 500K 运行边界

- 本轮只授权 500K formal training；未授权 1000K。
- checkpoint 为 2K、5K、10K、25K、50K、100K、150K、200K、300K、400K、500K。
- 相对 215HLA 2K smoke，不改变奖励、动作网格、观测、动作安全 mask、天气情景和采样器。
- 简单奖励：`terminal_grain_yield - 1.1*irrigation_mm - 1.58*nitrogen_kg_ha`，乘以 `0.001`；胁迫缓解项为 0。
- 本轮结果用于诊断训练步数能否改变高频小灌和固定施肥，不自动替代冻结基线。
