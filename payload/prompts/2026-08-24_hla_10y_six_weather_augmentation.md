# HLA lowIC 十年六天气情景 PPO 探索线

## 目标

在不改变 `054_00` 的 HLA lowIC 原始数据、训练/验证年份、动作网格、观测合同、奖励函数和安全约束的前提下，只扩大训练天气覆盖：将 2004--2013 十个训练年分别扩展为六个可追溯天气情景，并仍用 2014--2023 十个原始年份验证。

## 六个训练情景

- original：原始天气；
- early_dry：DAP 1--30 的 RAIN × 0.5；
- mid_dry：DAP 31--60 的 RAIN × 0.5；
- late_dry：DAP 61--90 的 RAIN × 0.5；
- early_wet：DAP 1--30 的 RAIN × 1.5；
- mid_wet：DAP 31--60 的 RAIN × 1.5。

只修改训练 WTH 中指定窗口的 `RAIN`。`SRAD/TMAX/TMIN`、原始 WTH、SOL、CUL、MZX、奖励与动作评价机制保持不变。

## 对照与执行门槛

1. 对照基线为 `054_00_hla_lowIC_expanded_action_maskableppo`，优先比较相同 seed=0、相同 25K 预算 checkpoint。
2. 先生成独立情景库并完成 hash、伪年份、文件名碰撞、静态输入和验证原样性审计。
3. 先跑 2K smoke；只验证数据接线、DSSAT episode、动作合法性、过程日志和内存上限，不把 2K 当作性能结论。
4. 204HLA 的分层采样 smoke 通过后，按用户 2026-08-24 明确授权运行连续 100K；checkpoint 为 10K/25K/50K/75K/100K。
5. 同时保存 PPO 优化指标、episode/情景覆盖、动作分布、资源投入、验证产量、PFP_N、WP_ET 回放和管理时序。
6. 训练中逐 PPO update 保存过程指标，训练结束后按 10K/25K/50K/75K/100K 回放原始验证集；如果最终坍缩，沿 checkpoint 和 update 日志定位是覆盖不足、critic 失稳、熵过快下降、mask/动作固定，还是奖励目标与农学指标不一致。

## 结果边界

数据增强成功至少要求：相同原始验证集上不劣于 054_00 的配对 checkpoint，动作不能固定为单一跨年模板，且产量、WP_ET、PFP_N 与水氮管理行为需要联合报告。不能因为 PPO 未领先而修改或压低冻结基线。
