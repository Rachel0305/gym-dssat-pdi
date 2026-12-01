# LC-E2 seed0/seed1 5K 产量、WP_ET、PFP-N 对照

## 目的

在不重新训练的前提下，对 LC-E2 的 5K seed0 和真实 seed1 checkpoint 做同口径 10 年串行回放，回答两个问题：

1. 每个 seed 的产量、WP_ET、PFP-N 是否相对 LC 四个基线改善；
2. seed0/seed1 的性能改善是否具有跨 seed 一致性。

## 固定口径

- 站点：LCA/LC，lowIC；验证年份 2014–2023。
- 策略：LC-E2 dual-branch weather reader，5K checkpoint；seed0 与真实 seed1 分开回放。
- WP_ET = grain yield / (10 × ETCP)，ETCP 使用 DSSAT 输出；PFP-N = grain yield / total N。
- 四基线：null、recorded_farmer_template、dssat_auto、official_extension_expert，来自 053_02 LC lowIC four baselines。
- 无预报对照：已有 matched-architecture seed0 no-forecast 5K 结果；如未运行 seed1 no-forecast，必须明确标注，不得假装有 seed1 因果对照。
- 不改奖励函数、动作评价、动作网格、观测编码或既有 checkpoint；不启动 10K。

## 输出

- seed0/seed1 逐年和均值汇总：产量、总灌溉、总施氮、ETCP、WP_ET、PFP-N；
- 各 seed 相对四基线逐年最高值的 strict wins 和平均差值；
- seed0 与 seed1 的均值差、胜出年份差异；
- 明确区分“相对四基线改善”和“相对无预报改善”。
