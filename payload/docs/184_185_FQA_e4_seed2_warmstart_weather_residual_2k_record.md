# FQ E4 warm-start weather residual paired 2K smoke

- Same FQ seed-1 no-forecast checkpoint 2000 used as source for both arms.
- Each arm continued for 2000 adaptation timesteps; this is source exposure 2K + adaptation 2K, not a from-scratch 2K run.
- Reward, action grid, action evaluation, safety masks, DSSAT inputs and year split were held fixed.

## Results

```json
{
  "source_checkpoint": "benchmark_results/180FQA_fqa_originIC_dual_branch_noforecast_control_2k_seed2_smoke2k/models/FQA/FQA_half_split_stress_aware_maskableppo_seed2_ckpt2000.zip",
  "train_years": [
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
  "validation_years": [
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
  "arms": {
    "forecast": {
      "model_path": "benchmark_results/184FQA_fqa_originIC_e4_warmstart_weather_residual_2k_seed2/models/FQA/FQA_e4_forecast_seed1_adaptation2k.zip",
      "initialization": {
        "source_zero_branch_l2": 2.842588186264038,
        "initialized_zero_branch_l2": 2.842588186264038,
        "zero_branch_max_abs_delta": 0.0,
        "weather_linear_weight_l2_after": 0.0
      },
      "evaluation_rows": 10,
      "mean_final_grnwt": 7256.593505859375,
      "mean_total_irrigation": 219.0,
      "mean_total_n": 240.0,
      "mean_pfp_n": 30.235806274414063,
      "action_gate": {
        "validation_rows": 10,
        "all_daily_files_exist": true,
        "all_actions_on_grid": true,
        "positive_actions_present": true,
        "positive_actions_after_dap1": true,
        "unique_action_sequences": 6,
        "action_audit_path": "benchmark_results/184FQA_fqa_originIC_e4_warmstart_weather_residual_2k_seed2/evaluation/action_audit.csv"
      }
    },
    "noforecast": {
      "model_path": "benchmark_results/185FQA_fqa_originIC_e4_warmstart_noforecast_control_2k_seed2/models/FQA/FQA_e4_noforecast_seed1_adaptation2k.zip",
      "initialization": {
        "source_zero_branch_l2": 2.842588186264038,
        "initialized_zero_branch_l2": 2.842588186264038,
        "zero_branch_max_abs_delta": 0.0,
        "weather_linear_weight_l2_after": 0.0
      },
      "evaluation_rows": 10,
      "mean_final_grnwt": 7331.8817138671875,
      "mean_total_irrigation": 216.0,
      "mean_total_n": 224.0,
      "mean_pfp_n": 32.594357045491535,
      "action_gate": {
        "validation_rows": 10,
        "all_daily_files_exist": true,
        "all_actions_on_grid": true,
        "positive_actions_present": true,
        "positive_actions_after_dap1": true,
        "unique_action_sequences": 9,
        "action_audit_path": "benchmark_results/185FQA_fqa_originIC_e4_warmstart_noforecast_control_2k_seed2/evaluation/action_audit.csv"
      }
    }
  },
  "paired_delta_forecast_minus_noforecast": {
    "mean_final_grnwt": -75.2882080078125,
    "mean_total_irrigation": 3.0,
    "mean_total_n": 16.0,
    "mean_pfp_n": -2.3585507710774714
  },
  "next_step_allowed": true
}
```

## Interpretation boundary

- This is a paired FQ smoke result. It does not establish cross-seed or cross-site superiority.
- WP_ET requires the separate DSSAT snapshot replay audit before final interpretation.
- 5K adaptation is not authorized by this record unless both paired arms pass the smoke gates.
