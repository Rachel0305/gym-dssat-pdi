# 124：SY 2017 滚动天气 oracle 执行记录

## 目的与边界

本轮验证“每次决策重新利用未来 7 天天气，是否会改变灌溉动作”。这是一个只读的 DSSAT 反事实 oracle，不是 PPO 训练，也不是 PPO 性能结果。固定 SYA/SY、originIC、seed=0、2017 年、N=0，只使用 I=[0,15,30,45] mm；管理方式为 PPO linked-management（`IRRIG=L, FERTI=L`）。DSSAT 原生自动灌溉和 `dssat_auto_external_n` 均未启用。

## 执行闸门

- 容器：`nifty_taussig`，解释器 `/opt/gym_dssat_pdi/bin/python`。
- `--dry-run` 通过；输入根、动作网格、年份、输出目录均正确。
- 单状态 smoke（2017/DAP45/actual）通过：7 个滚动决策、28 个候选，动作均在 mask 内，未发现传输 mismatch。
- 完整运行仅覆盖 DAP45、DAP60 × actual/wet/dry；共 168 个候选评估和 42 个选中动作记录。未训练、未启动 25K/50K/75K/100K，未做五情景正式 replay。
- RSS 约 400–500 MiB，未发生 OOM。

## 结果

滚动选中的 7 日动作序列（单位：mm）如下：

| 起始 DAP | actual | dry | wet |
|---|---|---|---|
| 45 | 30,0,0,0,0,0,0 | 30,0,0,0,0,0,0 | 0,0,0,0,0,0,15 |
| 60 | 30,0,0,0,0,0,0 | 45,0,0,0,0,0,0 | 0,0,15,0,0,0,0 |

因此天气条件下的动作切换得到确认：DAP45 的 wet 情景取消首日 30 mm 并在第 7 日补 15 mm；DAP60 的 dry 情景首日从 30 增至 45 mm，wet 情景改为第 3 日 15 mm。6 条完整 selected sequence 均到达季末 DAP125，独立 endpoint audit 的 action mismatch=0。

独立 endpoint audit 的季末 `grnwt`（kg/ha）为：

| 起始 DAP | actual | dry | wet |
|---|---:|---:|---:|
| 45 | 11106.0 | 11106.0 | 10887.7 |
| 60 | 11102.9 | 11177.0 | 11053.8 |

## 解释限制

这说明在经过 122 筛选的 SY 2017 水分响应状态中，天气可以形成不同的灌溉动作序列；它不能直接证明当前 PPO 已经学会天气响应。oracle 采用“候选动作 + 参考后缀”的季末产量选择，并非训练出的滚动 PPO 策略；雨量情景也是诊断性 actual/wet/dry，而不是经校准的概率预报。

另外，主 runner 的初版 selected-end 字段没有完整重放 7 日选中前缀，不能引用；本记录只采用独立 `audit_124_sya_rolling_selected_endpoints.py` 的 6 条完整重放结果。

## 下一步

若要验证“模型知道未来 7 天天气是否更好”，下一步应在同一 2017 状态上构造真正带 forecast 输入的 PPO 2K smoke，并用本 oracle 的动作切换作为机制对照；先比较 forecast/no-forecast 的动作变化率和季末 yield，再决定是否做 5K/10K。当前不批准长训练或冻结。
