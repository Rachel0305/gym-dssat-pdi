# 060_00 weather/action sensitivity audit

This read-only audit compares old PPO and forecast-enabled PPO daily evaluation outputs. It asks whether action timing and resource totals vary with yearly weather or simulated water/nitrogen stress.

Primary comparison: `046_10` SY old PPO checkpoint `100000` versus `046_09` SY raw-weather/forecast-observation PPO checkpoint `100000`. LC `053_00` and `059_00` are included as secondary fixed-template references.

## Main finding

The forecast-enabled SY PPO has forecast columns in the daily output, but its realized action pattern is still dominated by fixed early-season DAP/resource templates. Adding raw forecast features did not produce clear weather-responsive action adaptation in the existing run.

## Diversity and weather association summary

| run_key | years | unique_action_signatures | mode_action_signature_share | season_rain_range_mm | max_swfac_range | max_nstres_range | mean_total_irrigation_mm | sd_total_irrigation_mm | mean_total_nitrogen_kg_ha | sd_total_nitrogen_kg_ha | corr_total_i_vs_rain | corr_total_i_vs_max_swfac | corr_total_n_vs_max_nstres |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SY_forecast_04609_ckpt100000 | 10 | 1 | 1.0 | 405.5 | 1.0 | 0.483 | 45.0 | 0.0 | 80.0 | 0.0 |  |  |  |
| SY_old_04610_ckpt100000 | 10 | 4 | 0.6 | 405.5 | 0.0 | 0.033 | 240.0 | 0.0 | 236.0 | 12.0 |  |  | 0.0265 |

## Primary yearly action table

| run_key | year | season_rain_mm | max_swfac | max_nstres | total_irrigation_mm | total_nitrogen_kg_ha | irrigation_event_daps | nitrogen_event_daps | final_grain_kg_ha |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SY_forecast_04609_ckpt100000 | 2014 | 320.5 | 1.0 | 0.2254 | 45.0 | 80.0 | 1 | 1 | 6687.4005 |
| SY_forecast_04609_ckpt100000 | 2015 | 420.1 | 0.0 | 0.6206 | 45.0 | 80.0 | 1 | 1 | 9233.0566 |
| SY_forecast_04609_ckpt100000 | 2016 | 653.6 | 0.0 | 0.454 | 45.0 | 80.0 | 1 | 1 | 8015.1605 |
| SY_forecast_04609_ckpt100000 | 2017 | 267.2 | 1.0 | 0.1376 | 45.0 | 80.0 | 1 | 1 | 6003.1866 |
| SY_forecast_04609_ckpt100000 | 2018 | 465.2 | 0.0 | 0.3529 | 45.0 | 80.0 | 1 | 1 | 7923.9771 |
| SY_forecast_04609_ckpt100000 | 2019 | 587.2 | 0.5725 | 0.5381 | 45.0 | 80.0 | 1 | 1 | 8662.9559 |
| SY_forecast_04609_ckpt100000 | 2020 | 533.1 | 0.9333 | 0.4018 | 45.0 | 80.0 | 1 | 1 | 7553.1403 |
| SY_forecast_04609_ckpt100000 | 2021 | 520.2 | 0.0 | 0.5548 | 45.0 | 80.0 | 1 | 1 | 9360.5298 |
| SY_forecast_04609_ckpt100000 | 2022 | 672.7 | 0.0 | 0.5632 | 45.0 | 80.0 | 1 | 1 | 9761.2231 |
| SY_forecast_04609_ckpt100000 | 2023 | 497.9 | 0.3604 | 0.6096 | 45.0 | 80.0 | 1 | 1 | 9108.739 |
| SY_old_04610_ckpt100000 | 2014 | 320.5 | 0.0 | 0.0122 | 240.0 | 240.0 | 1;8;31;38;61;68;75;91;98;105 | 1;8;31;38;45 | 10890.2954 |
| SY_old_04610_ckpt100000 | 2015 | 420.1 | 0.0 | 0.0122 | 240.0 | 240.0 | 1;8;31;38;61;68;75;91;98;105 | 1;8;31;38;45 | 10573.6755 |
| SY_old_04610_ckpt100000 | 2016 | 653.6 | 0.0 | 0.0152 | 240.0 | 240.0 | 1;8;31;38;61;68;75;91;98;105 | 1;8;31;38;46 | 7804.0924 |
| SY_old_04610_ckpt100000 | 2017 | 267.2 | 0.0 | 0.0144 | 240.0 | 240.0 | 1;8;31;38;61;68;75;91;98;105 | 1;8;31;38;45 | 11125.6018 |
| SY_old_04610_ckpt100000 | 2018 | 465.2 | 0.0 | 0.017 | 240.0 | 200.0 | 1;8;31;38;45;52;61;68;75;91;98;105 | 1;8;31;39 | 8165.7507 |
| SY_old_04610_ckpt100000 | 2019 | 587.2 | 0.0 | 0.013 | 240.0 | 240.0 | 1;8;31;38;61;68;75;91;98;105 | 1;8;31;38;45 | 10246.2781 |
| SY_old_04610_ckpt100000 | 2020 | 533.1 | 0.0 | 0.0186 | 240.0 | 240.0 | 1;8;31;38;61;68;75;91;98;105 | 1;8;31;38;49 | 9919.6399 |
| SY_old_04610_ckpt100000 | 2021 | 520.2 | 0.0 | 0.0136 | 240.0 | 240.0 | 1;8;31;38;61;68;75;91;98;105 | 1;8;31;38;49 | 10132.5769 |
| SY_old_04610_ckpt100000 | 2022 | 672.7 | 0.0 | 0.0452 | 240.0 | 240.0 | 1;8;31;38;61;68;75;91;98;105 | 1;8;31;38;45 | 10692.1643 |
| SY_old_04610_ckpt100000 | 2023 | 497.9 | 0.0 | 0.016 | 240.0 | 240.0 | 1;8;31;38;61;68;75;91;98;105 | 1;8;31;38;45 | 11175.6604 |

## Action-day versus no-action-day context

Large standardized differences for `dap` combined with weak/unstable differences for rain or stress indicate a timing-template policy rather than a weather-triggered policy.

| run_key | run_label | action_type | feature | action_days | no_action_days | mean_on_action_days | mean_on_no_action_days | standardized_difference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SY_old_04610_ckpt100000 | SY old PPO 046_10 ckpt100000 | irrigation | dap | 102 | 1279 | 57.4216 | 65.3995 | -0.2011 |
| SY_old_04610_ckpt100000 | SY old PPO 046_10 ckpt100000 | irrigation | past7_rain_mm | 102 | 1279 | 21.4814 | 24.7249 | -0.102 |
| SY_old_04610_ckpt100000 | SY old PPO 046_10 ckpt100000 | irrigation | future7_rain_mm | 102 | 1279 | 24.501 | 24.859 | -0.0113 |
| SY_old_04610_ckpt100000 | SY old PPO 046_10 ckpt100000 | irrigation | swfac | 102 | 1279 | 0.0 | 0.0 | 0.0 |
| SY_old_04610_ckpt100000 | SY old PPO 046_10 ckpt100000 | irrigation | nstres | 102 | 1279 | 0.0003 | 0.0006 | -0.092 |
| SY_old_04610_ckpt100000 | SY old PPO 046_10 ckpt100000 | nitrogen | dap | 49 | 1332 | 24.3878 | 66.2973 | -1.0754 |
| SY_old_04610_ckpt100000 | SY old PPO 046_10 ckpt100000 | nitrogen | past7_rain_mm | 49 | 1332 | 11.0755 | 24.9786 | -0.4386 |
| SY_old_04610_ckpt100000 | SY old PPO 046_10 ckpt100000 | nitrogen | future7_rain_mm | 49 | 1332 | 14.9714 | 25.1953 | -0.3228 |
| SY_old_04610_ckpt100000 | SY old PPO 046_10 ckpt100000 | nitrogen | swfac | 49 | 1332 | 0.0 | 0.0 | 0.0 |
| SY_old_04610_ckpt100000 | SY old PPO 046_10 ckpt100000 | nitrogen | nstres | 49 | 1332 | 0.0006 | 0.0006 | 0.0136 |
| SY_forecast_04609_ckpt100000 | SY forecast PPO 046_09 ckpt100000 | irrigation | dap | 10 | 1371 | 1.0 | 65.2757 | -1.633 |
| SY_forecast_04609_ckpt100000 | SY forecast PPO 046_09 ckpt100000 | irrigation | past7_rain_mm | 10 | 1371 | 1.45 | 24.6533 | -0.731 |
| SY_forecast_04609_ckpt100000 | SY forecast PPO 046_09 ckpt100000 | irrigation | future7_rain_mm | 10 | 1371 | 8.28 | 24.9533 | -0.526 |
| SY_forecast_04609_ckpt100000 | SY forecast PPO 046_09 ckpt100000 | irrigation | swfac | 10 | 1371 | 0.0 | 0.0314 | -0.2013 |
| SY_forecast_04609_ckpt100000 | SY forecast PPO 046_09 ckpt100000 | irrigation | nstres | 10 | 1371 | 0.0 | 0.0436 | -0.3463 |
| SY_forecast_04609_ckpt100000 | SY forecast PPO 046_09 ckpt100000 | nitrogen | dap | 10 | 1371 | 1.0 | 65.2757 | -1.633 |
| SY_forecast_04609_ckpt100000 | SY forecast PPO 046_09 ckpt100000 | nitrogen | past7_rain_mm | 10 | 1371 | 1.45 | 24.6533 | -0.731 |
| SY_forecast_04609_ckpt100000 | SY forecast PPO 046_09 ckpt100000 | nitrogen | future7_rain_mm | 10 | 1371 | 8.28 | 24.9533 | -0.526 |
| SY_forecast_04609_ckpt100000 | SY forecast PPO 046_09 ckpt100000 | nitrogen | swfac | 10 | 1371 | 0.0 | 0.0314 | -0.2013 |
| SY_forecast_04609_ckpt100000 | SY forecast PPO 046_09 ckpt100000 | nitrogen | nstres | 10 | 1371 | 0.0 | 0.0436 | -0.3463 |

## Generated figures

- `benchmark_results/060_00_weather_action_sensitivity_audit/figures/060_00_action_timing_scatter.png`
- `benchmark_results/060_00_weather_action_sensitivity_audit/figures/060_00_action_timing_scatter.svg`
- `benchmark_results/060_00_weather_action_sensitivity_audit/figures/060_00_weather_stress_vs_action_totals.png`
- `benchmark_results/060_00_weather_action_sensitivity_audit/figures/060_00_weather_stress_vs_action_totals.svg`

## Output tables

- `benchmark_results/060_00_weather_action_sensitivity_audit/tables/060_00_daily_combined.csv`
- `benchmark_results/060_00_weather_action_sensitivity_audit/tables/060_00_yearly_action_weather_summary.csv`
- `benchmark_results/060_00_weather_action_sensitivity_audit/tables/060_00_action_diversity_by_run.csv`
- `benchmark_results/060_00_weather_action_sensitivity_audit/tables/060_00_action_day_context_association.csv`
- `benchmark_results/060_00_weather_action_sensitivity_audit/tables/060_00_action_events.csv`

## Interpretation for manuscript planning

Use these results as a guardrail against over-claiming weather-responsive RL. The defensible statement is that PPO can find high-performing resource templates under selected site conditions, while current forecast-feature augmentation alone did not demonstrate adaptive weather-conditioned action timing.
