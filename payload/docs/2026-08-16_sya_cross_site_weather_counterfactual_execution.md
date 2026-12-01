# 133_00 SY 跨站点天气替换只读敏感性审计

## 结论先说

- 使用 SY 111_00 seed=0 ckpt2000；固定 SY 的 base observation、DAP 和 action mask，只替换未来 7 天天气向量。
- 共审计 `1381` 个决策状态；没有训练，也没有把反事实动作执行进 DSSAT。
- 跨站点天气与 SY 作物状态不物理一致，因此本轮只判断策略是否读取天气，不能作为产量、WP_ET 或 PFP_N 证据。

## 来源站点结果

| weather_source   | source_station   |   decision_states |   action_change_rate |   action_change_rate_after_dap1 |   changed_rows | all_actions_legal   |   ood_feature_row_rate |
|:-----------------|:-----------------|------------------:|---------------------:|--------------------------------:|---------------:|:--------------------|-----------------------:|
| SY_real          | SYA              |              1381 |          0           |                     0           |              0 | True                |             0          |
| FQ_weather       | FQA              |              1381 |          0.000724113 |                     0.000734754 |              1 | True                |             0.00506879 |
| HL_weather       | HLA              |              1381 |          0.00144823  |                     0.00146951  |              2 | True                |             0.00506879 |
| LC_weather       | LCA              |              1381 |          0.000724113 |                     0.000734754 |              1 | True                |             0          |
| YC_weather       | YCA              |              1381 |          0.000724113 |                     0.000734754 |              1 | True                |             0.00506879 |

## 输出

- 逐状态决策：`benchmark_results/133_00_sya_cross_site_weather_counterfactual_readonly/133_00_cross_site_decisions.csv`
- 来源汇总：`benchmark_results/133_00_sya_cross_site_weather_counterfactual_readonly/133_00_source_summary.csv`
- JSON：`benchmark_results/133_00_sya_cross_site_weather_counterfactual_readonly/133_00_summary.json`

## 边界

- OOD 比例较高时，动作变化只能说明模型对分布外输入敏感，不能称为稳定天气响应。
- 下一步若要判断 originIC 是否缓冲天气，需要在 SY originIC 内做 oracle DSSAT 天气/动作价值测试。
- 本轮不批准任何长训练。
