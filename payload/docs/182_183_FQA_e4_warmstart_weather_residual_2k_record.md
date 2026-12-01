# FQ E4 warm-start weather residual paired 2K smoke

- Same FQ seed-1 no-forecast checkpoint 2000 used as source for both arms.
- Each arm continued for 2000 adaptation timesteps; this is source exposure 2K + adaptation 2K, not a from-scratch 2K run.
- Reward, action grid, action evaluation, safety masks, DSSAT inputs and year split were held fixed.

## Results

```json
{
  "source_checkpoint": "benchmark_results/175FQA_fqa_originIC_dual_branch_noforecast_control_5k_seed1/models/FQA/FQA_half_split_stress_aware_maskableppo_seed1_ckpt2000.zip",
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
      "model_path": "benchmark_results/182FQA_fqa_originIC_e4_warmstart_weather_residual_2k_seed1/models/FQA/FQA_e4_forecast_seed1_adaptation2k.zip",
      "initialization": {
        "source_zero_branch_l2": 3.23820424079895,
        "initialized_zero_branch_l2": 3.23820424079895,
        "zero_branch_max_abs_delta": 0.0,
        "weather_linear_weight_l2_after": 0.0
      },
      "evaluation_rows": 10,
      "mean_final_grnwt": 7273.4903564453125,
      "mean_total_irrigation": 219.0,
      "mean_total_n": 240.0,
      "mean_pfp_n": 30.306209818522138,
      "action_gate": {
        "validation_rows": 10,
        "all_daily_files_exist": true,
        "all_actions_on_grid": true,
        "positive_actions_present": true,
        "positive_actions_after_dap1": true,
        "unique_action_sequences": 4,
        "action_audit_path": "benchmark_results/182FQA_fqa_originIC_e4_warmstart_weather_residual_2k_seed1/evaluation/action_audit.csv"
      }
    },
    "noforecast": {
      "model_path": "benchmark_results/183FQA_fqa_originIC_e4_warmstart_noforecast_control_2k_seed1/models/FQA/FQA_e4_noforecast_seed1_adaptation2k.zip",
      "initialization": {
        "source_zero_branch_l2": 3.23820424079895,
        "initialized_zero_branch_l2": 3.23820424079895,
        "zero_branch_max_abs_delta": 0.0,
        "weather_linear_weight_l2_after": 0.0
      },
      "evaluation_rows": 10,
      "mean_final_grnwt": 7298.907653808594,
      "mean_total_irrigation": 219.0,
      "mean_total_n": 240.0,
      "mean_pfp_n": 30.412115224202473,
      "action_gate": {
        "validation_rows": 10,
        "all_daily_files_exist": true,
        "all_actions_on_grid": true,
        "positive_actions_present": true,
        "positive_actions_after_dap1": true,
        "unique_action_sequences": 6,
        "action_audit_path": "benchmark_results/183FQA_fqa_originIC_e4_warmstart_noforecast_control_2k_seed1/evaluation/action_audit.csv"
      }
    }
  },
  "paired_delta_forecast_minus_noforecast": {
    "mean_final_grnwt": -25.41729736328125,
    "mean_total_irrigation": 0.0,
    "mean_total_n": 0.0,
    "mean_pfp_n": -0.10590540568033546
  },
  "next_step_allowed": true
}
```

## DSSAT snapshot replay metrics

| arm | mean yield (kg/ha) | mean WP_ET (kg/m³) | mean PFP_N (kg/kg) | irrigation (mm) | N (kg/ha) |
| --- | ---: | ---: | ---: | ---: | ---: |
| forecast | 7273.49 | 1.938 | 33.667 | 219 | 240 |
| no-forecast control | 7298.91 | 1.980 | 33.822 | 219 | 240 |
| forecast − control | −25.42 | −0.042 | −0.156 | 0 | 0 |

The forecast weather branch did acquire non-zero sensitivity during adaptation
(post-adaptation weather-linear weight L2 ≈ 0.101; the paired zero-weather
control remained 0), but this did not translate into an aggregate validation
advantage in the 2K smoke.

## Interpretation boundary

- This is a paired FQ smoke result. It does not establish cross-seed or cross-site superiority.
- WP_ET/PFP_N above come from the separate DSSAT snapshot replay, not from the
  internal PPO validation summary alone.
- The basic action smoke gate passed, but the performance gate did not: forecast
  was below the paired control on yield, WP_ET and PFP_N. Do not extend this arm
  to 5K as a claimed rescue without a new explicit decision.
