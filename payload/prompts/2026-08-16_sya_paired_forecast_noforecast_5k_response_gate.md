# 140_00 SY paired forecast/no-forecast PPO 5K response gate

## 目的

在 139 rolling oracle 已证明天气可以改变理论最优灌溉动作后，训练两套严格配对的 SY PPO，检查模型是否能学会利用滚动 7 天天气：

1. no-forecast：046_02 raw observation；
2. forecast：在同一 raw observation 后追加 date+1 至 date+7 的逐日完美天气（28 个特征）。

## 固定条件

- SYA/SY、originIC、seed=0；训练年 2005--2013，验证年 2014--2023。
- 两个分支使用完全相同的 16 格动作、reward、安全 mask、PPO 超参数和 DSSAT 输入。
- 只改变是否追加 rolling 7-day forecast；不改变动作空间、奖励、土壤初始条件或训练/验证年份。
- 不启用 native DSSAT automatic irrigation；不使用 `dssat_auto_external_n`；不修改源 WTH。
- 2K smoke 使用 checkpoint 1K/2K；配对 5K 使用 checkpoint 2K/5K。禁止 25K、50K、75K、100K。

## 执行顺序

1. 两个分支分别 dry-run；
2. 两个分支分别串行 2K smoke；
3. 只有两边的 smoke 都通过动作格、DAP1 后动作、累计量传输和 forecast 列闸门，才分别启动 5K；
4. 5K 结束后按相同 checkpoint/年份对齐比较产量、灌溉、N、PFP_N、动作变化率、跨年 signature 和 WP_ET 可用性。

## 响应 gate

- forecast 分支的 28 个天气列必须存在并在季内变化；
- 两分支动作都必须在 16 格内，request/safe 传输无 mismatch，且不能所有正动作都集中在 DAP1；
- forecast 相对 no-forecast 应报告动作变化和指标差异，但不能把 2K/5K 结果写成稳定优越性；
- 若 forecast 分支动作变化更多但产量下降，结论是“学到了天气相关行为但尚未学会正确利用”；若动作和性能均改善，才批准进入独立 seed 验证；若仍无响应，则停止增加训练步数。

## 资源与停止规则

- 每个分支单独容器进程、CPU、串行运行；发现 OOM、输出覆盖、输入根不一致或 gate 失败立即停止。
- WP_ET 只有 Summary.OUT/ETCP 有效时才报告；缺失时保持 unavailable，不从逐日 CSV 猜测。
