# 141E1 SY 天气编码 2K 验证记录

## 验证范围

E1 只把 140F 的 28 个逐日天气值替换为 12 个有界时序摘要。reward、安全 mask、16 动作格、PPO、seed、年份和输入根保持不变。反事实审计固定同一基础状态和 action mask，只交换其他年份同 DAP 的 E1 天气向量；不训练，也不把交换动作执行进 DSSAT。

## 1K/2K 指标对照

| branch           |   checkpoint_step |   validation_years |   mean_yield_kg_ha |   mean_irrigation_mm |   mean_n_kg_ha |   mean_pfp_n |   mean_irrigation_events |   mean_n_events |   unique_action_sequences |
|:-----------------|------------------:|-------------------:|-------------------:|---------------------:|---------------:|-------------:|-------------------------:|----------------:|--------------------------:|
| E1               |              1000 |                 10 |            9996.69 |                240   |            240 |      41.6529 |                     12   |               3 |                         2 |
| E1               |              2000 |                 10 |            9986.91 |                240   |            240 |      41.6121 |                     11.3 |               3 |                         6 |
| 140F_flat28      |              1000 |                 10 |            9453.51 |                117   |            240 |      39.3896 |                      5.8 |               4 |                         3 |
| 140F_flat28      |              2000 |                 10 |            9752.27 |                124.5 |            240 |      40.6344 |                      4.8 |               4 |                         4 |
| 140N_no_forecast |              1000 |                 10 |            9963.41 |                240   |            240 |      41.5142 |                     11.9 |               2 |                         8 |
| 140N_no_forecast |              2000 |                 10 |           10005    |                240   |            240 |      41.6873 |                      9.6 |               4 |                         4 |

## 严格动作审计

```json
{
  "checkpoint_step": 2000,
  "validation_rows": 10,
  "daily_rows": 1381,
  "raw_safe_mismatch_rows": 0,
  "safe_action_cumulative_transmission_mismatch_fields": 0,
  "off_grid_action_fields": 0,
  "positive_action_rows_after_dap1": 123,
  "unique_nonzero_action_pairs": 5,
  "nonzero_action_pairs": [
    "I0/N40",
    "I0/N80",
    "I15/N0",
    "I30/N0",
    "I45/N120"
  ],
  "new_action_levels_used": true,
  "strict_gate_passed": true,
  "raw_safe_note": "raw/safe differences are reported but are not transmission failures when the safety layer intentionally changes a request"
}
```

## 同状态天气响应

- 决策状态：1381；swap 动作变化率：0.0000%；shuffled 动作变化率：0.0000%。
- 所有变体动作合法：True；反事实动作未执行进 DSSAT。

## 5K 判定

- five_k_candidate：`False`；5K 未执行。
- WP_ET 因缺少有效 Summary.OUT/ETCP 保持 unavailable，未从逐日 CSV 推断。
- 2K 仅用于链路、早期动作与天气输入敏感性诊断，不能表述为稳定性能优势。
