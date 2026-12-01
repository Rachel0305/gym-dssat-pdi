# LC E2 天气预报版五情景策略查验图

- 策略：156LC LC-E2 dual-branch weather reader，seed0，5K checkpoint。
- WP_ET/PFP-N：157LC 只读 ETCP replay；四基线来自 053_02 LC lowIC four baselines。
- 验证年份：2014–2023；每年一个五情景日过程图。
- 跨验证年份不同 action sequence 数：`2`。
- WP_ET = grain yield / (10 × ETCP)；零施氮情景 PFP-N 为 N/A。

## 解释边界

这些图用于检查 LC-E2 是否随年度天气、土壤水和胁迫调整动作，不把某一年或单一指标领先写成全面优于四基线。历史 WTH 是 perfect hindcast，不等于真实预报误差评估。
