# 061_00 LC weather-augmentation smoke record

- Status: `completed`.
- Augmented input root: `DSSAT_auto_validation/lca_lowIC_weather_augmented_061_00`.
- Weather mapping CSV: `benchmark_results/061_00_lca_lowIC_weather_augmentation_smoke_maskableppo/configs/061_00_weather_variant_mapping.csv`.
- Training timesteps: `5000`.
- Checkpoints: `[1000, 2500, 5000]`.
- Train variants: original, early_dry, mid_dry, early_wet.
- Validation: original 2014-2023 only.
- First smoke perturbation: rainfall only; no temperature perturbation.

## Perturbation design

- `early_dry`: DAP 1-30 rainfall x 0.5.
- `mid_dry`: DAP 31-60 rainfall x 0.5.
- `early_wet`: DAP 1-30 rainfall x 1.5.
- Rationale: AgMIP/C3MP-style climate sensitivity perturbations modify daily climate series directly; 0.5/1.5 rainfall multipliers are an appropriate smoke-level stress range. RL rationale is domain randomization: broaden environment distribution so fixed templates are no longer always safe.
- Literature basis checked on 2026-08-08: AgMIP/C3MP uses protocol-based crop-model sensitivity tests over carbon-temperature-water changes, and the C3MP protocol range includes precipitation changes limited to +/-50%. Crop RL simulators such as gym-DSSAT, CropGym, and WOFOSTGym motivate simulated crop environments for training agromanagement policies under variable weather and management conditions.

## 2026-08-08 smoke interpretation

- The 5K smoke completed in `nifty_taussig` with `/opt/gym_dssat_pdi`.
- The augmented training set had 36 LC training seasons: 9 original train years x 4 variants.
- Original-year validation remained restricted to 2014-2023.
- `ckpt1000`: 3 unique validation action signatures; mean yield `8815.0245`; mean irrigation `193.5`; mean N `240.0`.
- `ckpt2500`: 4 unique validation action signatures; mean yield `8856.1608`; mean irrigation `204.0`; mean N `240.0`.
- `ckpt5000`: 6 unique validation action signatures; mean yield `6304.5540`; mean irrigation `72.0`; mean N `236.0`.

Decision: keep `061_00` as a mechanism smoke, not as a result candidate. The smoke supports the hypothesis that weather augmentation can start to break a single fixed action template, because action signatures increased from the previous fixed-template behavior to 3-6 signatures. However, 5K timesteps are too short for 36 augmented training seasons: reset coverage is sparse and `ckpt5000` collapses in yield. The next useful run, if pursued, should be a longer but still bounded augmented-training test with enough episodes to cover the pseudo-years more evenly, then selected by the original-year validation metrics plus action-weather sensitivity.

## Split / pseudo-year mapping

| station_code | site | source_year | year | variant | split | rain_multiplier | window |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LCA | LC | 2005 | 2035 | early_dry | train | 0.5 | dap_1_30 |
| LCA | LC | 2005 | 2075 | early_wet | train | 1.5 | dap_1_30 |
| LCA | LC | 2005 | 2055 | mid_dry | train | 0.5 | dap_31_60 |
| LCA | LC | 2005 | 2005 | original | train | 1.0 | none |
| LCA | LC | 2006 | 2036 | early_dry | train | 0.5 | dap_1_30 |
| LCA | LC | 2006 | 2076 | early_wet | train | 1.5 | dap_1_30 |
| LCA | LC | 2006 | 2056 | mid_dry | train | 0.5 | dap_31_60 |
| LCA | LC | 2006 | 2006 | original | train | 1.0 | none |
| LCA | LC | 2007 | 2037 | early_dry | train | 0.5 | dap_1_30 |
| LCA | LC | 2007 | 2077 | early_wet | train | 1.5 | dap_1_30 |
| LCA | LC | 2007 | 2057 | mid_dry | train | 0.5 | dap_31_60 |
| LCA | LC | 2007 | 2007 | original | train | 1.0 | none |
| LCA | LC | 2008 | 2038 | early_dry | train | 0.5 | dap_1_30 |
| LCA | LC | 2008 | 2078 | early_wet | train | 1.5 | dap_1_30 |
| LCA | LC | 2008 | 2058 | mid_dry | train | 0.5 | dap_31_60 |
| LCA | LC | 2008 | 2008 | original | train | 1.0 | none |
| LCA | LC | 2009 | 2039 | early_dry | train | 0.5 | dap_1_30 |
| LCA | LC | 2009 | 2079 | early_wet | train | 1.5 | dap_1_30 |
| LCA | LC | 2009 | 2059 | mid_dry | train | 0.5 | dap_31_60 |
| LCA | LC | 2009 | 2009 | original | train | 1.0 | none |
| LCA | LC | 2010 | 2040 | early_dry | train | 0.5 | dap_1_30 |
| LCA | LC | 2010 | 2080 | early_wet | train | 1.5 | dap_1_30 |
| LCA | LC | 2010 | 2060 | mid_dry | train | 0.5 | dap_31_60 |
| LCA | LC | 2010 | 2010 | original | train | 1.0 | none |
| LCA | LC | 2011 | 2041 | early_dry | train | 0.5 | dap_1_30 |
| LCA | LC | 2011 | 2081 | early_wet | train | 1.5 | dap_1_30 |
| LCA | LC | 2011 | 2061 | mid_dry | train | 0.5 | dap_31_60 |
| LCA | LC | 2011 | 2011 | original | train | 1.0 | none |
| LCA | LC | 2012 | 2042 | early_dry | train | 0.5 | dap_1_30 |
| LCA | LC | 2012 | 2082 | early_wet | train | 1.5 | dap_1_30 |
| LCA | LC | 2012 | 2062 | mid_dry | train | 0.5 | dap_31_60 |
| LCA | LC | 2012 | 2012 | original | train | 1.0 | none |
| LCA | LC | 2013 | 2043 | early_dry | train | 0.5 | dap_1_30 |
| LCA | LC | 2013 | 2083 | early_wet | train | 1.5 | dap_1_30 |
| LCA | LC | 2013 | 2063 | mid_dry | train | 0.5 | dap_31_60 |
| LCA | LC | 2013 | 2013 | original | train | 1.0 | none |
| LCA | LC | 2014 | 2014 | validation_original | validation | 1.0 | none |
| LCA | LC | 2015 | 2015 | validation_original | validation | 1.0 | none |
| LCA | LC | 2016 | 2016 | validation_original | validation | 1.0 | none |
| LCA | LC | 2017 | 2017 | validation_original | validation | 1.0 | none |
| LCA | LC | 2018 | 2018 | validation_original | validation | 1.0 | none |
| LCA | LC | 2019 | 2019 | validation_original | validation | 1.0 | none |
| LCA | LC | 2020 | 2020 | validation_original | validation | 1.0 | none |
| LCA | LC | 2021 | 2021 | validation_original | validation | 1.0 | none |
| LCA | LC | 2022 | 2022 | validation_original | validation | 1.0 | none |
| LCA | LC | 2023 | 2023 | validation_original | validation | 1.0 | none |

## Validation action-weather audit summary

| checkpoint_step | years | unique_action_signatures | mean_total_irrigation_mm | sd_total_irrigation_mm | mean_total_nitrogen_kg_ha | sd_total_nitrogen_kg_ha | corr_total_i_vs_rain | corr_total_i_vs_max_swfac | corr_total_n_vs_max_nstres |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1000 | 10 | 3 | 193.5 | 20.6216 | 240.0 | 0.0 | -0.0793 | -0.3855 |  |
| 2500 | 10 | 4 | 204.0 | 13.7477 | 240.0 | 0.0 | -0.0793 | -0.4664 |  |
| 5000 | 10 | 6 | 72.0 | 9.0 | 236.0 | 12.0 | 0.3062 | -0.2161 |  |

## Validation action details

| station_code | year | checkpoint_step | daily_exists | action_signature | row_count | total_irrigation_mm | total_nitrogen_kg_ha | irrigation_event_count | nitrogen_event_count | max_swfac | max_nstres | season_rain_mm | final_grain_kg_ha | irrigation_event_daps | nitrogen_event_daps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LCA | 2014 | 1000 | True | DAP1:I45/N120; DAP8:I0/N80; DAP9:I30/N0; DAP31:I45/N0; DAP38:I15/N40; DAP61:I45/N0; DAP91:I45/N0 | 102 | 225.0 | 240.0 | 6 | 3 | 0.2233 | 0.0122 | 204.1 | 10475.2161 | 1;9;31;38;61;91 | 1;8;38 |
| LCA | 2015 | 1000 | True | DAP1:I45/N120; DAP8:I0/N80; DAP9:I30/N0; DAP31:I45/N0; DAP38:I15/N40; DAP61:I45/N0; DAP91:I45/N0 | 99 | 225.0 | 240.0 | 6 | 3 | 0.1765 | 0.0122 | 328.6 | 10079.3854 | 1;9;31;38;61;91 | 1;8;38 |
| LCA | 2016 | 1000 | True | DAP1:I45/N120; DAP8:I0/N80; DAP9:I30/N0; DAP31:I45/N0; DAP38:I15/N40; DAP61:I45/N0 | 93 | 180.0 | 240.0 | 5 | 3 | 0.0 | 0.0122 | 298.5 | 8394.1345 | 1;9;31;38;61 | 1;8;38 |
| LCA | 2017 | 1000 | True | DAP1:I45/N120; DAP8:I0/N80; DAP9:I30/N0; DAP31:I45/N0; DAP38:I15/N40; DAP61:I45/N0 | 94 | 180.0 | 240.0 | 5 | 3 | 0.7623 | 0.0122 | 170.2 | 8108.6688 | 1;9;31;38;61 | 1;8;38 |
| LCA | 2018 | 1000 | True | DAP1:I45/N120; DAP8:I0/N80; DAP9:I30/N0; DAP31:I45/N0; DAP38:I15/N40; DAP61:I45/N0 | 87 | 180.0 | 240.0 | 5 | 3 | 0.9018 | 0.0122 | 194.7 | 4475.1163 | 1;9;31;38;61 | 1;8;38 |
| LCA | 2019 | 1000 | True | DAP1:I45/N120; DAP8:I0/N80; DAP9:I30/N0; DAP31:I45/N0; DAP38:I15/N40; DAP61:I45/N0 | 92 | 180.0 | 240.0 | 5 | 3 | 0.5775 | 0.0122 | 206.2 | 9605.2325 | 1;9;31;38;61 | 1;8;38 |
| LCA | 2020 | 1000 | True | DAP1:I45/N40; DAP8:I0/N80; DAP9:I30/N0; DAP15:I0/N80; DAP31:I45/N0; DAP38:I15/N40; DAP61:I45/N0 | 92 | 180.0 | 240.0 | 5 | 4 | 0.0 | 0.0122 | 254.3 | 7698.7341 | 1;9;31;38;61 | 1;8;15;38 |
| LCA | 2021 | 1000 | True | DAP1:I45/N120; DAP8:I0/N80; DAP9:I30/N0; DAP31:I45/N0; DAP38:I15/N40; DAP61:I45/N0; DAP91:I45/N0 | 96 | 225.0 | 240.0 | 6 | 3 | 0.0 | 0.0122 | 297.0 | 11022.2827 | 1;9;31;38;61;91 | 1;8;38 |
| LCA | 2022 | 1000 | True | DAP1:I45/N120; DAP8:I0/N80; DAP9:I30/N0; DAP31:I45/N0; DAP38:I15/N40; DAP61:I45/N0 | 95 | 180.0 | 240.0 | 5 | 3 | 0.0 | 0.0122 | 444.2 | 10404.4189 | 1;9;31;38;61 | 1;8;38 |
| LCA | 2023 | 1000 | True | DAP1:I45/N120; DAP8:I0/N80; DAP9:I30/N0; DAP31:I45/N0; DAP38:I15/N40; DAP61:I45/N0 | 88 | 180.0 | 240.0 | 5 | 3 | 0.7476 | 0.0122 | 492.2 | 7887.0557 | 1;9;31;38;61 | 1;8;38 |
| LCA | 2014 | 2500 | True | DAP1:I45/N0; DAP2:I0/N80; DAP8:I0/N80; DAP9:I30/N0; DAP15:I0/N80; DAP31:I30/N0; DAP38:I30/N0; DAP61:I30/N0; DAP68:I30/N0; DAP91:I30/N0 | 102 | 225.0 | 240.0 | 7 | 3 | 0.0 | 0.0122 | 204.1 | 10516.7273 | 1;9;31;38;61;68;91 | 2;8;15 |
| LCA | 2015 | 2500 | True | DAP1:I45/N0; DAP2:I0/N80; DAP8:I0/N80; DAP9:I30/N0; DAP15:I0/N80; DAP31:I30/N0; DAP38:I30/N0; DAP61:I30/N0; DAP68:I30/N0; DAP91:I30/N0 | 99 | 225.0 | 240.0 | 7 | 3 | 0.1727 | 0.0122 | 328.6 | 10081.2787 | 1;9;31;38;61;68;91 | 2;8;15 |
| LCA | 2016 | 2500 | True | DAP1:I45/N0; DAP2:I0/N80; DAP8:I0/N80; DAP9:I30/N0; DAP15:I0/N80; DAP31:I30/N0; DAP38:I30/N0; DAP61:I30/N0; DAP68:I30/N0 | 93 | 195.0 | 240.0 | 6 | 3 | 0.0 | 0.0122 | 298.5 | 8403.9612 | 1;9;31;38;61;68 | 2;8;15 |
| LCA | 2017 | 2500 | True | DAP1:I45/N0; DAP2:I0/N80; DAP8:I0/N80; DAP9:I30/N0; DAP15:I0/N80; DAP31:I30/N0; DAP38:I30/N0; DAP61:I30/N0; DAP68:I30/N0 | 94 | 195.0 | 240.0 | 6 | 3 | 0.7607 | 0.0122 | 170.2 | 8124.1125 | 1;9;31;38;61;68 | 2;8;15 |
| LCA | 2018 | 2500 | True | DAP1:I45/N0; DAP2:I0/N80; DAP8:I0/N80; DAP9:I30/N0; DAP15:I0/N80; DAP31:I30/N0; DAP38:I30/N0; DAP61:I30/N0; DAP68:I30/N0 | 87 | 195.0 | 240.0 | 6 | 3 | 0.8991 | 0.0122 | 194.7 | 4697.6288 | 1;9;31;38;61;68 | 2;8;15 |
| LCA | 2019 | 2500 | True | DAP1:I45/N0; DAP2:I0/N80; DAP8:I0/N80; DAP9:I30/N0; DAP15:I0/N80; DAP31:I30/N0; DAP38:I30/N0; DAP60:I15/N0; DAP67:I30/N0; DAP74:I15/N0 | 92 | 195.0 | 240.0 | 7 | 3 | 0.575 | 0.0122 | 206.2 | 9734.7211 | 1;9;31;38;60;67;74 | 2;8;15 |
| LCA | 2020 | 2500 | True | DAP1:I45/N0; DAP2:I0/N80; DAP8:I0/N80; DAP9:I30/N0; DAP15:I0/N80; DAP31:I30/N0; DAP38:I30/N0; DAP61:I30/N0; DAP68:I30/N0 | 92 | 195.0 | 240.0 | 6 | 3 | 0.0 | 0.0122 | 254.3 | 7698.7341 | 1;9;31;38;61;68 | 2;8;15 |
| LCA | 2021 | 2500 | True | DAP1:I45/N0; DAP2:I0/N80; DAP8:I0/N80; DAP9:I30/N0; DAP15:I0/N80; DAP31:I30/N0; DAP38:I30/N0; DAP61:I30/N0; DAP68:I30/N0; DAP91:I30/N0 | 96 | 225.0 | 240.0 | 7 | 3 | 0.0 | 0.0122 | 297.0 | 11022.4451 | 1;9;31;38;61;68;91 | 2;8;15 |
| LCA | 2022 | 2500 | True | DAP1:I45/N0; DAP2:I0/N80; DAP8:I0/N80; DAP9:I30/N0; DAP15:I0/N80; DAP31:I30/N0; DAP38:I30/N0; DAP60:I15/N0; DAP67:I30/N0; DAP74:I15/N0 | 95 | 195.0 | 240.0 | 7 | 3 | 0.0 | 0.0122 | 444.2 | 10404.3298 | 1;9;31;38;60;67;74 | 2;8;15 |
| LCA | 2023 | 2500 | True | DAP1:I45/N0; DAP2:I0/N80; DAP8:I0/N80; DAP9:I30/N0; DAP15:I0/N80; DAP31:I30/N0; DAP38:I30/N0; DAP59:I15/N0; DAP66:I30/N0; DAP73:I15/N0 | 88 | 195.0 | 240.0 | 7 | 3 | 0.7474 | 0.0122 | 492.2 | 7877.6697 | 1;9;31;38;59;66;73 | 2;8;15 |
| LCA | 2014 | 5000 | True | DAP1:I45/N120; DAP8:I0/N80; DAP81:I30/N40 | 102 | 75.0 | 240.0 | 2 | 3 | 0.8938 | 0.0122 | 204.1 | 3875.7584 | 1;81 | 1;8;81 |
| LCA | 2015 | 5000 | True | DAP1:I45/N120; DAP8:I0/N80; DAP72:I30/N40 | 99 | 75.0 | 240.0 | 2 | 3 | 0.8391 | 0.0122 | 328.6 | 7854.1364 | 1;72 | 1;8;72 |
| LCA | 2016 | 5000 | True | DAP1:I45/N120; DAP8:I0/N80; DAP75:I30/N40 | 93 | 75.0 | 240.0 | 2 | 3 | 0.0 | 0.0122 | 298.5 | 8422.9315 | 1;75 | 1;8;75 |
| LCA | 2017 | 5000 | True | DAP1:I45/N120; DAP8:I0/N80; DAP75:I30/N40 | 94 | 75.0 | 240.0 | 2 | 3 | 0.9023 | 0.0122 | 170.2 | 3598.9651 | 1;75 | 1;8;75 |
| LCA | 2018 | 5000 | True | DAP1:I45/N120; DAP8:I0/N80 | 87 | 45.0 | 200.0 | 1 | 2 | 0.9515 | 0.0122 | 194.7 | 1420.8731 | 1 | 1;8 |
| LCA | 2019 | 5000 | True | DAP1:I45/N120; DAP8:I0/N80; DAP67:I30/N40 | 92 | 75.0 | 240.0 | 2 | 3 | 0.9036 | 0.0122 | 206.2 | 6504.0564 | 1;67 | 1;8;67 |
| LCA | 2020 | 5000 | True | DAP1:I45/N120; DAP8:I0/N80; DAP75:I30/N40 | 92 | 75.0 | 240.0 | 2 | 3 | 0.9562 | 0.0122 | 254.3 | 5329.3854 | 1;75 | 1;8;75 |
| LCA | 2021 | 5000 | True | DAP1:I45/N120; DAP8:I0/N80; DAP72:I30/N40 | 96 | 75.0 | 240.0 | 2 | 3 | 0.801 | 0.0122 | 297.0 | 9942.0538 | 1;72 | 1;8;72 |
| LCA | 2022 | 5000 | True | DAP1:I45/N120; DAP8:I0/N80; DAP75:I30/N40 | 95 | 75.0 | 240.0 | 2 | 3 | 0.0 | 0.0122 | 444.2 | 10428.0383 | 1;75 | 1;8;75 |
| LCA | 2023 | 5000 | True | DAP1:I45/N120; DAP8:I0/N80; DAP66:I30/N40 | 88 | 75.0 | 240.0 | 2 | 3 | 0.9244 | 0.0122 | 492.2 | 5669.342 | 1;66 | 1;8;66 |

## Normalized outputs

- `evaluation/061_00_training_checkpoint_inventory.csv` <- `evaluation/032_22_training_checkpoint_inventory.csv`
- `evaluation/061_00_checkpoint_validation_summary.csv` <- `evaluation/032_22_checkpoint_validation_summary.csv`
- `evaluation/061_00_validation_summary_by_station_checkpoint.csv` <- `evaluation/032_22_validation_summary_by_station_checkpoint.csv`
- `logs/061_00_training_year_reset_counts.csv` <- `logs/032_22_training_year_reset_counts.csv`
- `061_00_engine_result.json` <- `032_22_result.json`
