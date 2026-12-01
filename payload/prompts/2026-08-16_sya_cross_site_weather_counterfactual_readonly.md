# 133_00 SY 跨站点天气替换只读敏感性审计

## 目的

判断“SY originIC 天气增量是否太弱”。固定 SY 111_00 seed=0、2K checkpoint 的每个验证决策状态、DAP、作物/土壤 observation 和原始动作 mask，只替换 observation 末尾的未来 7 天天气向量：

- `SY_real`：SY 本年份同 DAP 未来 7 天；
- `FQ_weather`、`HL_weather`、`LC_weather`、`YC_weather`：对应站点同年份、同 DAP（按各站点 planting date 对齐）的未来 7 天。

只调用 PPO 的确定性 `predict`，不训练、不重新运行 DSSAT、不把任何反事实动作执行进环境。跨站点天气与 SY 当前作物状态不物理一致，因此只能作为“策略输入敏感性”诊断，不能作为产量或论文性能结果。

## 必查内容

- 每个来源站点的动作变化率、DAP>1 后变化率、按年份变化率；
- 所有动作是否仍在 16-action mask 内；
- 替换后的 forecast 特征是否超出 observation 约定范围 `[-5,5]`，并报告 OOD 比例；
- 只使用 SY 的 originIC 输入和 111 checkpoint；不切换 lowIC，不重新训练。

## 解释边界

- 所有站点天气替换仍 0%：当前策略基本忽略天气，不能归因于 SY 年际天气幅度小；
- 只有极端跨站点天气导致变化：属于 OOD 敏感性，不算稳定天气响应；
- 出现稳定变化：只能说明策略读取了天气，仍需独立 DSSAT oracle 验证是否带来收益。

## 安全边界

本轮禁止 5K/10K/25K/50K/75K/100K、任何长训练、任何五情景 replay 和任何反事实 DSSAT 执行。
