# LC seed1 E2 / 无预报 2K checkpoint 回放

## 目的

验证 LC-E2 seed1 是否在 2K 到 5K 训练过程中发生性能退化。只读回放已经训练好的 2K checkpoint，不重新训练、不改奖励函数、不改动作评价机制、不改动作网格。

## 对照

- 站点：LCA/LC，lowIC；验证年 2014–2023。
- 策略：LC-E2 seed1 天气分支 vs matched-architecture seed1 无预报 control。
- 两者均使用各自已有的 2000-step checkpoint。
- 计算产量、总灌溉、总施氮、ETCP、WP_ET 和 PFP-N，并与此前 5K 回放配对比较。

## 判定

- 若 E2 的 2K 表现优于或接近无预报、而 5K 变差，说明主要问题是训练继续进行后的策略退化/动作坍缩。
- 若 E2 在 2K 也明显落后，才需要进一步怀疑天气分支表达或其与策略学习的匹配性。
