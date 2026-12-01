# 097_00 FQ ncost=2.5 checkpoint-onset diagnostic

在 `nifty_taussig` 容器中使用 `/opt/gym_dssat_pdi/bin/python`，复现 096 的 FQ/FQA originIC seed=0 条件，定位策略后期塌缩从哪个 checkpoint 开始。

## 固定条件

- raw observation、无天气预报、训练 2005--2013、验证 2014--2023。
- 16 动作格：I=[0,15,30,45] mm，N=[0,40,80,120] kg/ha。
- 唯一 reward 干预：`nitrogen_cost=2.5`；PPO 与安全层全部沿用 096。
- lr=3e-4、gamma=1、gae=1、n_steps=batch=144、n_epochs=5、ent_coef=.01、net=[64,64]。
- 总步数 25,000；保存 checkpoint：1K、2K、5K、10K、15K、25K。

## 逐 checkpoint 审计

对每个 checkpoint 审计：10 年 daily 完整性、动作格、raw→safe→DSSAT mismatch、DAP1 后动作、非零动作组合数、跨年 action signature；跨年闸门排除已知原始 2018 输入异常。

`mechanism_pass` 规则：无传输/越格错误、至少 3 个非零动作组合、DAP1 后仍有动作、跨年 signature>1、少数 signature 至少覆盖 2 年、排除 2018 后仍有至少 2 个 signature。

## 严格边界

- 本任务只做 checkpoint onset diagnostic；不做五情景 replay，不使用 corrected 2018 作为性能结论。
- 禁止 `dssat_auto_external_n`、外部施氮、天气预报、50K/75K/100K 和任何新 reward/网络改动。
- 如果存在通过闸门的早期 checkpoint，只记录为候选，不自动冻结；后续 replay 另行审批。
- WP_ET 不从训练汇总推断。
