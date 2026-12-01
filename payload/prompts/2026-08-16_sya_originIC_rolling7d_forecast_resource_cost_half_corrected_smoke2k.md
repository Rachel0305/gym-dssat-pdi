# SY rolling-7d forecast resource-cost 0.5 倍（修正版）2K smoke

## 目的

127 诊断后，单独测试降低资源成本是否能减少低投入策略塌缩。129 修正了配置层级：直接修改实际 PPO 环境 `config_all_year_direct_action_safe_ppo.yaml` 生成的 runtime reward，而不是只修改未被环境使用的上层配置。

## 唯一改变

- runtime `water_cost: 0.10 → 0.05`；
- runtime `nitrogen_cost: 0.25 → 0.125`。

SYA/SY、originIC、seed=0、rolling 7-day forecast、28 个天气特征、16 格动作、PPO linked-management、奖励其余项和安全规则均不变。DSSAT 原生自动灌溉、`dssat_auto_external_n`、5K/10K/25K/100K 均不启用。

## 闸门

- dry-run 必须打印并核验有效 runtime reward 为 water=0.05、nitrogen=0.125。
- 2K 只保存 1K/2K；10/10 验证年份 daily 输出齐全，forecast 列变化，动作在网格内，request→safe/raw→safe mismatch=0。
- 比较动作熵、跨年 signature、非零动作比例、产量、灌溉、PFP_N；WP_ET 缺失时不推算。

## 判定

- 只有动作多样性和产量同时改善，才考虑下一步 5K。
- 若只增加动作但产量下降，则停止 resource-cost 方向，不继续调大训练步数。
