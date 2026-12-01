# HL / YC / FQ：SY 天气预报框架迁移验证

## 目的

检验 SY 的 E1/E2 天气特征编码和 dual-branch PPO 结构迁移到 HLA/HL、YCA/YC、FQA/FQ 后，是否相对同站点、同结构、天气分支置零的无预报 control 带来改善。

## 固定条件

- 每个站点使用自己的既定输入 profile、训练/验证年份和站点模板。
- forecast 与 no-forecast 使用相同 seed=1、动作网格、reward、安全约束、PPO 参数和 dual-branch 网络；唯一改变因素是 12 维天气分支是否读取 rolling-7d actionable forecast。
- 必须显式设置共享引擎 `forecast.engine.base03222.SEED = 1`，避免隐藏全局 seed 没有切换。
- 先 2K smoke；只有该站点 forecast 和 no-forecast 两个 smoke 均通过，才运行该站点 5K。
- 不启动 10K 或更长训练，不修改已有 SY/LC 结果。

## 判定指标

对每个站点分别比较 2K 和 5K checkpoint 的产量、总灌溉、总施氮、ETCP、WP_ET、PFP-N、动作序列数和逐年胜负。若只有部分站点改善，结论应写成站点依赖；若三站点均无改善，再考虑重新设计训练稳定性或站点适配参数。
