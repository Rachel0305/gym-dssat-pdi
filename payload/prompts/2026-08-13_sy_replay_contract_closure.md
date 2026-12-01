# 072 SY exact replay contract closure

在 071 审计发现 046_06 误用 042_10/040_36 wrapper 后，使用与 070 direct evaluator 完全相同的 `032_22` 环境、16 动作网格、originIC 输入、raw/no-forecast observation 和安全配置；仅在 episode 结束时额外保存 DSSAT snapshot。

只执行 SYA/2014/checkpoint 25000 一个季节，不训练、不修改冻结结果或旧 replay 脚本。比较 saved training endpoint、direct evaluator endpoint、exact replay endpoint；容差固定 0.5 kg/ha。只有 exact replay 通过才允许恢复完整五情景 replay。
