# 161 SYA weather augmentation pilot smoke

- Status: `completed`.
- Training: SYA 2005 with six existing weather scenarios; timesteps=2000.
- Validation: original SYA [2014] only; not formal generalization validation.
- Controlled change: weather input root and training scenario mapping only.
- Unchanged: reward, action safety, observation contract, cultivar, soil, MZX, and PPO action grid.

## Preflight

```json
{
  "task": "161_sya_weather_aug_pilot_smoke2k",
  "station_code": "SYA",
  "source_year": 2005,
  "train_rows": 6,
  "validation_rows": 1,
  "train_variants": [
    "original",
    "early_dry",
    "mid_dry",
    "late_dry",
    "early_wet",
    "mid_wet"
  ],
  "validation_years": [
    2014
  ],
  "weather_audit": [
    {
      "variant": "original",
      "source_weather": "DSSAT_auto_validation/multisite_new_cultivar_inputs_013/SY/CNSY0501.WTH",
      "target_weather": "DSSAT_auto_validation/multisite_weather_scenario_bank_160_v1/SY/CNSY0501.WTH",
      "source_sha256": "695c79ce7ef9f38dc75ba5d0b296b9a51e95307c76d52e154a2bf067c5ee6323",
      "target_sha256": "695c79ce7ef9f38dc75ba5d0b296b9a51e95307c76d52e154a2bf067c5ee6323",
      "changed_rain_rows": 0,
      "nonwindow_rain_changes": 0,
      "temperature_or_radiation_mismatch_rows": 0,
      "rain_ratio_errors": 0,
      "source_total_rain_mm": 690.8,
      "target_total_rain_mm": 690.8,
      "passed": true
    },
    {
      "variant": "early_dry",
      "source_weather": "DSSAT_auto_validation/multisite_new_cultivar_inputs_013/SY/CNSY0501.WTH",
      "target_weather": "DSSAT_auto_validation/multisite_weather_scenario_bank_160_v1/SY/CNSY3001.WTH",
      "source_sha256": "695c79ce7ef9f38dc75ba5d0b296b9a51e95307c76d52e154a2bf067c5ee6323",
      "target_sha256": "3afc6b2de6add98f5c4581f93ed55856868f77eadb739a7511e8187aa00a783a",
      "changed_rain_rows": 9,
      "nonwindow_rain_changes": 0,
      "temperature_or_radiation_mismatch_rows": 0,
      "rain_ratio_errors": 0,
      "source_total_rain_mm": 690.8,
      "target_total_rain_mm": 641.5999999999999,
      "passed": true
    },
    {
      "variant": "mid_dry",
      "source_weather": "DSSAT_auto_validation/multisite_new_cultivar_inputs_013/SY/CNSY0501.WTH",
      "target_weather": "DSSAT_auto_validation/multisite_weather_scenario_bank_160_v1/SY/CNSY4201.WTH",
      "source_sha256": "695c79ce7ef9f38dc75ba5d0b296b9a51e95307c76d52e154a2bf067c5ee6323",
      "target_sha256": "0f63754e859c8544313b651aaab2c8d9f59fc5e7f9dd914220694bf2eadf211d",
      "changed_rain_rows": 11,
      "nonwindow_rain_changes": 0,
      "temperature_or_radiation_mismatch_rows": 0,
      "rain_ratio_errors": 0,
      "source_total_rain_mm": 690.8,
      "target_total_rain_mm": 646.1999999999999,
      "passed": true
    },
    {
      "variant": "late_dry",
      "source_weather": "DSSAT_auto_validation/multisite_new_cultivar_inputs_013/SY/CNSY0501.WTH",
      "target_weather": "DSSAT_auto_validation/multisite_weather_scenario_bank_160_v1/SY/CNSY5401.WTH",
      "source_sha256": "695c79ce7ef9f38dc75ba5d0b296b9a51e95307c76d52e154a2bf067c5ee6323",
      "target_sha256": "0e9141ccaea5192758fbca5f9d462723a96211d8920cae3e0cc6716092f0b42b",
      "changed_rain_rows": 11,
      "nonwindow_rain_changes": 0,
      "temperature_or_radiation_mismatch_rows": 0,
      "rain_ratio_errors": 0,
      "source_total_rain_mm": 690.8,
      "target_total_rain_mm": 604.0,
      "passed": true
    },
    {
      "variant": "early_wet",
      "source_weather": "DSSAT_auto_validation/multisite_new_cultivar_inputs_013/SY/CNSY0501.WTH",
      "target_weather": "DSSAT_auto_validation/multisite_weather_scenario_bank_160_v1/SY/CNSY6601.WTH",
      "source_sha256": "695c79ce7ef9f38dc75ba5d0b296b9a51e95307c76d52e154a2bf067c5ee6323",
      "target_sha256": "e7a0deb8706c34186f71082a1a3ea84c8da18125416c311d11f366bb811e3e2e",
      "changed_rain_rows": 9,
      "nonwindow_rain_changes": 0,
      "temperature_or_radiation_mismatch_rows": 0,
      "rain_ratio_errors": 0,
      "source_total_rain_mm": 690.8,
      "target_total_rain_mm": 739.9999999999999,
      "passed": true
    },
    {
      "variant": "mid_wet",
      "source_weather": "DSSAT_auto_validation/multisite_new_cultivar_inputs_013/SY/CNSY0501.WTH",
      "target_weather": "DSSAT_auto_validation/multisite_weather_scenario_bank_160_v1/SY/CNSY7801.WTH",
      "source_sha256": "695c79ce7ef9f38dc75ba5d0b296b9a51e95307c76d52e154a2bf067c5ee6323",
      "target_sha256": "f381b3c1b2802ea3457a32bba319a4768a649c9fc862b8ba538f790592938a3a",
      "changed_rain_rows": 11,
      "nonwindow_rain_changes": 0,
      "temperature_or_radiation_mismatch_rows": 0,
      "rain_ratio_errors": 0,
      "source_total_rain_mm": 690.8,
      "target_total_rain_mm": 735.5999999999999,
      "passed": true
    },
    {
      "variant": "validation_original",
      "source_weather": "DSSAT_auto_validation/multisite_new_cultivar_inputs_013/SY/CNSY1401.WTH",
      "target_weather": "DSSAT_auto_validation/multisite_weather_scenario_bank_160_v1/SY/CNSY1401.WTH",
      "source_sha256": "14a4ee4e10013460595a1bc1d348469f6e5550e070c721e7f8bc8aa8f8f36c1e",
      "target_sha256": "14a4ee4e10013460595a1bc1d348469f6e5550e070c721e7f8bc8aa8f8f36c1e",
      "changed_rain_rows": 0,
      "nonwindow_rain_changes": 0,
      "temperature_or_radiation_mismatch_rows": 0,
      "rain_ratio_errors": 0,
      "source_total_rain_mm": 409.00000000000006,
      "target_total_rain_mm": 409.00000000000006,
      "passed": true
    }
  ],
  "static_input_audit": {
    "source_static_file_count": 416,
    "target_static_file_count": 416,
    "missing_static_files": [],
    "extra_static_files": [],
    "mismatched_static_files": [],
    "passed": true
  },
  "issues": [],
  "next_step_allowed": true
}
```
