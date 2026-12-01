# 142E2 SY 双通道天气读取 2K 验证记录

## 结论边界

E2 保留 E1 的全部观测、reward、动作和训练设置，只把 25 维基础状态与 12 维天气分别编码后合并。天气交换审计固定基础状态、DAP 和 mask，只替换其他年份同 DAP 的天气向量；反事实动作未执行进 DSSAT。

## 1K/2K 指标

| branch           |   checkpoint_step |   validation_years |   mean_yield_kg_ha |   mean_irrigation_mm |   mean_n_kg_ha |   mean_pfp_n |   mean_irrigation_events |   mean_n_events |   unique_action_sequences |
|:-----------------|------------------:|-------------------:|-------------------:|---------------------:|---------------:|-------------:|-------------------------:|----------------:|--------------------------:|
| E2_dual_branch   |              1000 |                 10 |            9930.97 |                240   |            240 |      41.3791 |                      6   |               3 |                         9 |
| E2_dual_branch   |              2000 |                 10 |           10000    |                240   |            240 |      41.6667 |                      6.6 |               3 |                        10 |
| E1_single_reader |              1000 |                 10 |            9996.69 |                240   |            240 |      41.6529 |                     12   |               3 |                         2 |
| E1_single_reader |              2000 |                 10 |            9986.91 |                240   |            240 |      41.6121 |                     11.3 |               3 |                         6 |
| 140F_flat28      |              1000 |                 10 |            9453.51 |                117   |            240 |      39.3896 |                      5.8 |               4 |                         3 |
| 140F_flat28      |              2000 |                 10 |            9752.27 |                124.5 |            240 |      40.6344 |                      4.8 |               4 |                         4 |
| 140N_no_forecast |              1000 |                 10 |            9963.41 |                240   |            240 |      41.5142 |                     11.9 |               2 |                         8 |
| 140N_no_forecast |              2000 |                 10 |           10005    |                240   |            240 |      41.6873 |                      9.6 |               4 |                         4 |

## 架构与动作审计

```json
{
  "architecture": {
    "loaded_extractor": "__main__.DualBranchBaseWeatherExtractor",
    "checks": {
      "extractor_class_is_dual_branch": true,
      "features_dim_is_96": true,
      "base_dim_is_25": true,
      "weather_dim_is_12": true,
      "downstream_net_arch_is_64_64": true
    },
    "passed": true
  },
  "strict_action": {
    "checkpoint_step": 2000,
    "validation_rows": 10,
    "daily_rows": 1381,
    "raw_safe_mismatch_rows": 0,
    "safe_action_cumulative_transmission_mismatch_fields": 0,
    "off_grid_action_fields": 0,
    "positive_action_rows_after_dap1": 70,
    "unique_nonzero_action_pairs": 8,
    "nonzero_action_pairs": [
      "I0/N40",
      "I0/N80",
      "I15/N0",
      "I15/N40",
      "I30/N0",
      "I30/N80",
      "I30/N120",
      "I45/N0"
    ],
    "new_action_levels_used": true,
    "strict_gate_passed": true
  }
}
```

## 天气响应

- 决策状态：1381；swap 动作变化率：6.2274%；shuffled 动作变化率：4.8516%。
- 天气响应闸门：`True`；所有变体动作合法：`True`。

## 5K 判定

- 性能保护闸门：`True`；five_k_candidate：`True`；5K 未执行。
- WP_ET 缺少有效 ETCP，保持 unavailable。2K 结果只用于诊断，不能写成稳定优势。
