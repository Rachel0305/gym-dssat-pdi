# 106_00 FQ weather-sensitivity audit

## Scope

- 只读加载 FQ seed=1 ckpt2000 与 seed=0 ckpt10000，验证 2014--2023；没有训练、五情景 replay 或论文性能重算。
- 使用原 originIC、16 格动作、无 forecast、无 external-N、DSSAT 自动灌溉安全包装。

## Gate

- `weather_fields_with_crossyear_variation`: `4`
- `weather_field_ranges_seed1`: `{'rain': 47.0, 'srad': 23.762, 'tmax': 20.6, 'tmin': 59.1}`
- `weather_varied_dap_groups_seed1`: `6`
- `nonforced_action_invariant_groups_seed1`: `5`
- `semantic_weather_names_in_model_vector`: `[]`
- `observation_weather_names_resolved`: `False`
- `observation_variant_2k_candidate`: `True`

## Interpretation

- 模型输入向量未暴露语义天气字段名；天气列来自环境当前天气元数据，不能据此声称模型已接收天气。
- `nonforced_action_invariant_groups_seed1` 只表示相同 DAP 上天气有变化、合法动作不止一个但确定性动作仍相同；不是天气因果证明。
- 只有 `observation_variant_2k_candidate=true` 才允许下一步追加当日 rain/srad/tmax/tmin 的隔离 2K smoke；不引入 future forecast。

## Same-DAP action summary

| model_label | dap | action_unique | legal_action_max | rain_range | tmax_range |
| --- | --- | --- | --- | --- | --- |
| seed0_ckpt10000 | 1 | 1 | 16 | 0.9 | 6.6 |
| seed0_ckpt10000 | 8 | 1 | 12 | 27.5 | 19.2 |
| seed0_ckpt10000 | 15 | 1 | 12 | 39.4 | 15.3 |
| seed0_ckpt10000 | 32 | 3 | 12 | 33.8 | 10.4 |
| seed0_ckpt10000 | 61 | 2 | 4 | 47.0 | 10.2 |
| seed0_ckpt10000 | 82 | 1 | 1 | 14.6 | 11.2 |
| seed1_ckpt2000 | 1 | 1 | 16 | 0.9 | 6.6 |
| seed1_ckpt2000 | 8 | 1 | 12 | 27.5 | 19.2 |
| seed1_ckpt2000 | 15 | 1 | 4 | 39.4 | 15.3 |
| seed1_ckpt2000 | 32 | 1 | 1 | 33.8 | 10.4 |
| seed1_ckpt2000 | 61 | 1 | 4 | 47.0 | 10.2 |
| seed1_ckpt2000 | 82 | 1 | 2 | 14.6 | 11.2 |

## Signatures

| model_label | seed | year | action_signature | nonzero_action_count |
| --- | --- | --- | --- | --- |
| seed1_ckpt2000 | 1 | 2014 | DAP1 I45/N40 | DAP8 I0/N40 | DAP9 I30/N0 | DAP15 I0/N40 | DAP22 I0/N40 | DAP29 I0/N40 | DAP31 I30/N0 | DAP36 I0/N40 | DAP38 I30/N0 | 9 |
| seed1_ckpt2000 | 1 | 2015 | DAP1 I45/N40 | DAP8 I0/N40 | DAP9 I30/N0 | DAP15 I0/N40 | DAP22 I0/N40 | DAP29 I0/N40 | DAP31 I30/N0 | DAP36 I0/N40 | DAP38 I30/N0 | 9 |
| seed1_ckpt2000 | 1 | 2016 | DAP1 I45/N40 | DAP8 I0/N40 | DAP9 I30/N0 | DAP15 I0/N40 | DAP22 I0/N40 | DAP29 I0/N40 | DAP31 I30/N0 | DAP36 I0/N40 | DAP38 I30/N0 | 9 |
| seed1_ckpt2000 | 1 | 2017 | DAP1 I45/N40 | DAP8 I0/N40 | DAP9 I30/N0 | DAP15 I0/N40 | DAP22 I0/N40 | DAP29 I0/N40 | DAP31 I30/N0 | DAP36 I0/N40 | DAP38 I30/N0 | 9 |
| seed1_ckpt2000 | 1 | 2018 | DAP1 I45/N40 | DAP8 I0/N40 | DAP9 I30/N0 | DAP15 I0/N40 | DAP22 I0/N40 | DAP29 I0/N40 | DAP31 I30/N0 | DAP36 I0/N40 | DAP38 I30/N0 | 9 |
| seed1_ckpt2000 | 1 | 2019 | DAP1 I45/N40 | DAP8 I0/N40 | DAP9 I30/N0 | DAP15 I0/N40 | DAP22 I0/N40 | DAP29 I0/N40 | DAP31 I30/N0 | DAP36 I0/N40 | DAP38 I30/N0 | 9 |
| seed1_ckpt2000 | 1 | 2020 | DAP1 I45/N40 | DAP8 I0/N40 | DAP9 I30/N0 | DAP15 I0/N40 | DAP22 I0/N40 | DAP29 I0/N40 | DAP31 I30/N0 | DAP36 I0/N40 | DAP38 I30/N0 | 9 |
| seed1_ckpt2000 | 1 | 2021 | DAP1 I45/N40 | DAP8 I0/N40 | DAP9 I30/N0 | DAP15 I0/N40 | DAP22 I0/N40 | DAP29 I0/N40 | DAP31 I30/N0 | DAP36 I0/N40 | DAP38 I30/N0 | 9 |
| seed1_ckpt2000 | 1 | 2022 | DAP1 I45/N40 | DAP8 I0/N40 | DAP9 I30/N0 | DAP15 I0/N40 | DAP22 I0/N40 | DAP29 I0/N40 | DAP31 I30/N0 | DAP36 I0/N40 | DAP38 I30/N0 | 9 |
| seed1_ckpt2000 | 1 | 2023 | DAP1 I45/N40 | DAP8 I0/N40 | DAP9 I30/N0 | DAP15 I0/N40 | DAP22 I0/N40 | DAP29 I0/N40 | DAP31 I30/N0 | DAP36 I0/N40 | DAP74 I30/N0 | 9 |
| seed0_ckpt10000 | 0 | 2014 | DAP1 I45/N0 | DAP2 I0/N40 | DAP8 I0/N40 | DAP15 I0/N40 | DAP25 I0/N40 | DAP32 I45/N80 | DAP40 I15/N0 | DAP47 I15/N0 | DAP54 I15/N0 | DAP61 I15/N0 | 10 |
| seed0_ckpt10000 | 0 | 2015 | DAP1 I45/N0 | DAP2 I0/N40 | DAP8 I0/N40 | DAP15 I0/N40 | DAP22 I0/N40 | DAP30 I0/N40 | DAP37 I0/N40 | DAP41 I15/N0 | DAP48 I15/N0 | DAP55 I15/N0 | DAP62 I15/N0 | DAP69 I15/N0 | DAP76 I15/N0 | DAP83 I15/N0 | 14 |
| seed0_ckpt10000 | 0 | 2016 | DAP1 I45/N0 | DAP2 I0/N40 | DAP8 I0/N40 | DAP15 I0/N40 | DAP22 I0/N40 | DAP31 I45/N80 | DAP38 I15/N0 | DAP45 I15/N0 | DAP52 I15/N0 | DAP59 I15/N0 | 10 |
| seed0_ckpt10000 | 0 | 2017 | DAP1 I45/N0 | DAP2 I0/N40 | DAP8 I0/N40 | DAP15 I0/N40 | DAP22 I0/N40 | DAP31 I45/N80 | DAP38 I15/N0 | DAP45 I15/N0 | DAP52 I15/N0 | DAP59 I15/N0 | 10 |
| seed0_ckpt10000 | 0 | 2018 | DAP1 I45/N0 | DAP2 I0/N40 | DAP8 I0/N40 | DAP15 I0/N40 | DAP22 I0/N40 | DAP31 I45/N80 | DAP38 I15/N0 | DAP45 I15/N0 | DAP52 I15/N0 | DAP59 I15/N0 | 10 |
| seed0_ckpt10000 | 0 | 2019 | DAP1 I45/N0 | DAP2 I0/N40 | DAP8 I0/N40 | DAP15 I0/N40 | DAP22 I0/N40 | DAP32 I0/N40 | DAP39 I30/N40 | DAP46 I15/N0 | DAP53 I15/N0 | DAP60 I15/N0 | DAP67 I15/N0 | DAP74 I15/N0 | 12 |
| seed0_ckpt10000 | 0 | 2020 | DAP1 I45/N0 | DAP2 I0/N40 | DAP8 I0/N40 | DAP15 I0/N40 | DAP23 I0/N40 | DAP31 I45/N80 | DAP41 I15/N0 | DAP48 I15/N0 | DAP55 I15/N0 | DAP62 I15/N0 | 10 |
| seed0_ckpt10000 | 0 | 2021 | DAP1 I45/N0 | DAP2 I0/N40 | DAP8 I0/N40 | DAP15 I0/N40 | DAP22 I0/N40 | DAP30 I0/N40 | DAP33 I15/N0 | DAP37 I0/N40 | DAP40 I15/N0 | DAP47 I15/N0 | DAP54 I15/N0 | DAP61 I15/N0 | DAP68 I15/N0 | DAP75 I15/N0 | 14 |
| seed0_ckpt10000 | 0 | 2022 | DAP1 I45/N0 | DAP2 I0/N40 | DAP8 I0/N40 | DAP15 I0/N40 | DAP22 I0/N40 | DAP30 I0/N40 | DAP34 I15/N0 | DAP37 I0/N40 | DAP41 I15/N0 | DAP48 I15/N0 | DAP55 I15/N0 | DAP62 I15/N0 | DAP69 I15/N0 | DAP76 I15/N0 | 14 |
| seed0_ckpt10000 | 0 | 2023 | DAP1 I45/N0 | DAP2 I0/N40 | DAP8 I0/N40 | DAP15 I0/N40 | DAP22 I0/N40 | DAP30 I0/N40 | DAP33 I15/N0 | DAP37 I0/N40 | DAP40 I15/N0 | DAP47 I15/N0 | DAP54 I15/N0 | DAP61 I15/N0 | DAP68 I15/N0 | DAP75 I15/N0 | 14 |
