# 137_00 SY full-DSSAT 天气状态反事实

## 实验边界

- 只读取 126_00 已训练的 SY seed=0 2K、10K 模型；未训练、未继续训练。
- 只改变每条轨迹的 rendered DSSAT WTH 副本；源 WTH 不变。
- 未来 7 天观测仍使用真实历史天气表，目的是单独观察天气经 DSSAT 状态传递后的间接动作响应。
- 未使用 `dssat_auto_external_n`，也没有把 native automatic irrigation 作为 PPO 动作。

## 结果

| scenario    |   model_year_pairs |   matched_steps |   action_changed_rows |   action_change_rate |   action_change_rate_after_dap1 |   mean_abs_swfac_delta |   max_abs_swfac_delta |   mean_abs_nstres_delta |   max_abs_grnwt_delta | all_perturbed_actions_legal   |   perturbed_request_safe_mismatch_count |
|:------------|-------------------:|----------------:|----------------------:|---------------------:|--------------------------------:|-----------------------:|----------------------:|------------------------:|----------------------:|:------------------------------|----------------------------------------:|
| rain_half   |                  6 |             801 |                     0 |           0          |                      0          |              0.0837529 |                     1 |             2.18029e-08 |               4988.41 | True                          |                                       0 |
| rain_double |                  6 |             816 |                     1 |           0.00122549 |                      0.00128205 |              0.0252187 |                     1 |             0.000360799 |               3883.71 | True                          |                                       0 |

## 解释边界

- 有效目录是 `..._rerun2`。`..._rerun1` 使用了错误的 WTH 字段宽度（把四个 6 字符天气字段写成 7 字符），因此保留为失败 provenance，不能引用。
- rerun2 已恢复 DSSAT 的固定列格式；源 `CNSY1701.WTH` SHA-256 与 rendered `real` 副本一致，半雨/双雨副本的降雨总量分别严格为原始的 0.5/2 倍。
- 三个年份、两个 checkpoint 的状态确实变化，但动作变化极少：半雨 0/801 个匹配决策，双雨 1/816 个匹配决策；所有动作均合法，request→safe mismatch=0。
- 因此本轮支持“天气可以经 DSSAT 改变土壤/作物状态，但当前策略几乎不把这种间接状态变化转成动作变化”，不支持“PPO 已经实现稳定天气自适应”。
- 未来 7 天观测在本轮固定为历史控制值；若要测试“模型同时看到改变后的天气预报”，需另做 forecast-aligned 分支，不能把本轮结果当成完整天气预报实验。

## 输出

- 日轨迹：`benchmark_results/137_00_sya_full_dssat_weather_state_counterfactual_rerun2/137_00_daily_trajectories.csv`
- 终点：`benchmark_results/137_00_sya_full_dssat_weather_state_counterfactual_rerun2/137_00_endpoints.csv`
- 天气状态与动作对比：`benchmark_results/137_00_sya_full_dssat_weather_state_counterfactual_rerun2/137_00_weather_state_action_comparison.csv`
- 渲染 WTH provenance：`benchmark_results/137_00_sya_full_dssat_weather_state_counterfactual_rerun2/137_00_rendered_weather_provenance.json`

本轮仅用于判断 DSSAT 状态是否变化以及 PPO 是否把状态变化转为动作变化；不据此新增产量、WP_ET、PFP_N 或全面优越性结论。WP_ET 未从缺少 ET 分母的输出中推断。
