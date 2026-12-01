# 202HLA HLA lowIC 十年六天气情景库记录

## 实验定位

- 新工作线；不覆盖 160、054 或其他既有输入和结果。
- 复用生成器：`src/weather_scenario_bank_160.py`。
- 原始输入：`DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual`，与 054_00 lowIC 一致。
- 新输入根：`DSSAT_auto_validation/hla_lowIC_weather_scenario_bank_202_v1`。
- 只扰动训练天气 RAIN；验证 2014--2023 保持原样。

## 生成前审计

```json
{
  "task": "202HLA_hla_lowIC_weather_scenario_bank_v1",
  "source_input_root": "DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual",
  "target_input_root": "DSSAT_auto_validation/hla_lowIC_weather_scenario_bank_202_v1",
  "manifest_output_root": "benchmark_results/202HLA_hla_lowIC_weather_scenario_bank_v1",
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
  "planned_training_rows": 60,
  "planned_variants": [
    "original",
    "early_dry",
    "mid_dry",
    "late_dry",
    "early_wet",
    "mid_wet"
  ],
  "unique_pseudo_years": 60,
  "unique_target_weather_files": 60,
  "duplicate_pseudo_years": [],
  "duplicate_target_weather_files": [],
  "augmented_validation_filename_collisions": [],
  "source_weather_hashes": {
    "DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL/CNHL0401.WTH": "88b2152c933e743bafadd1739122f2348d2d1fcc241626145a2b5d4c3587daac",
    "DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL/CNHL0501.WTH": "0cb72d6657801bd2458df63279b54cd8b05ee47b11eba550c3f1027b95d6b21b",
    "DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL/CNHL0601.WTH": "00b382e2e65777e81c7c4d410ad2fc91380ffee745f1a4647bfb99828b4a6ec3",
    "DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL/CNHL0701.WTH": "651024e17af1236f6fefaa263225e328149e113c7288e620ccc487e7a2b9a5ae",
    "DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL/CNHL0801.WTH": "524dece23e9e77027ac396ac4609bd93b90435959f64dd890e6dbb735d2f6d56",
    "DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL/CNHL0901.WTH": "0f8ec9f6d2b9eba53fda9d84d558146508b8de0dd6eab11353a7e61b3391879f",
    "DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL/CNHL1001.WTH": "6a97c1b020a0f694db71a19d3bb9d304fab61900d110e9c03aef44b662d48ce3",
    "DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL/CNHL1101.WTH": "99bcd43426b667be15b92e7e64ac887bad7e52e874798a7d553b176630555d92",
    "DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL/CNHL1201.WTH": "9626c543b59a179dd9f220702675af40ff640bf4b1119d1a70dcf77a40774094",
    "DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL/CNHL1301.WTH": "416b3e48453ec0f3f9878be6c9e375e83363e549198c8722749333277ee84ff6",
    "DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL/CNHL1401.WTH": "bc58d5a121e1709451c56f5adedcb9c6b7cc9770992d580f9daad8e28de459cb",
    "DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL/CNHL1501.WTH": "efda8da0eec28d21a4de6616f667f5a3d4e9a0f1910642d2ad1278675ab5e6fb",
    "DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL/CNHL1601.WTH": "fc12bce9af7608313513092b54db7124c0822707479a957844a18999e7ee8716",
    "DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL/CNHL1701.WTH": "8c9b3f83cafb14f1dbc25ce8375d32d16577f14b545800e6936f2f6620f2bdae",
    "DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL/CNHL1801.WTH": "ce60b5292b1015257d2936f38f4e5c105401eab548d7e006b57b6b3150be3783",
    "DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL/CNHL1901.WTH": "2a165f7d4d6ecc9690915e8b6e1d56994fc75004c5820daee5ffa55c5428a3db",
    "DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL/CNHL2001.WTH": "39b85a61af5e224578bd1e2f16fe3ea9ce3569423c24dd0155eff9d3339014c9",
    "DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL/CNHL2101.WTH": "25ab508a536a11c454040bedc7a7ad69e0c83270cd791e324fdde3b8495e6f70",
    "DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL/CNHL2201.WTH": "cea62477ee3a21136066130597458c821b6b27e4c0522908f6a461b9a5d00d1f",
    "DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL/CNHL2301.WTH": "e969af3978de779583a128d1268c438b65fa388b5e6aa2becbd5e56d721c0aee"
  },
  "issues": [],
  "next_step_allowed": true
}
```

## 生成后审计

```json
{
  "task": "202HLA_hla_lowIC_weather_scenario_bank_v1",
  "status": "completed_generation_and_audit",
  "source_input_root": "DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual",
  "target_input_root": "DSSAT_auto_validation/hla_lowIC_weather_scenario_bank_202_v1",
  "manifest_csv": "benchmark_results/202HLA_hla_lowIC_weather_scenario_bank_v1/202HLA_weather_scenario_manifest.csv",
  "train_rows": 60,
  "validation_rows": 10,
  "source_year_count": 10,
  "variant_count": 6,
  "unique_target_weather_paths": 60,
  "source_weather_modified": false,
  "validation_weather_hash_mismatch_rows": 0,
  "static_source_file_count": 7,
  "static_target_file_count": 7,
  "static_hash_mismatch_files": [],
  "issues": [],
  "next_step_allowed": true
}
```
