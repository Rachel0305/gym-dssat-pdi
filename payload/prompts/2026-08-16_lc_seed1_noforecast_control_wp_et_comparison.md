# LC-E2 seed1 matched no-forecast control

## 目的

建立 LC-E2 seed1 的同结构无预报对照，用于判断天气输入表达是否带来额外价值。仅将 12 维天气分支输入固定为 0；不改奖励函数、动作评价、动作网格、站点、lowIC 输入、训练年份、验证年份或 PPO 网络结构。

## 执行顺序

1. 先运行 2K smoke，确认任务 ID、LCA/LC/lowIC、seed=1、动作与 E2 一致，控制审计通过，输出包含 2K gate。
2. 只有 2K gate 通过后，运行授权的 5K seed1 训练。
3. 用同一 5K checkpoint、同一 10 年验证年份回放，与 LC-E2 seed1 比较产量、WP_ET、PFP-N、灌溉和施氮。

## 关键控制

- 必须在运行前显式设置共享引擎 `forecast.engine.base03222.SEED = 1`，运行后恢复原值；不能只依赖 JSON 中的 seed 字段。
- 不启动 10K 或更长训练，不改既有 E2 checkpoint。
- WP_ET = grain yield / (10 × ETCP)；PFP-N = grain yield / total N。
