# FQ/YC transfer WP_ET completion and FQ independent-seed validation

## 目的

补齐上一轮 HL/YC/FQ SY-weather-framework transfer 的效率指标，并检查 FQ 的小幅优势是否能够跨随机种子复现。

## 固定范围

- 不修改奖励函数、动作评价、动作网格、DSSAT 输入、站点年份或天气特征定义。
- `WP_ET` 只对已经完成的冻结 checkpoint 做串行 DSSAT replay，不重新训练。
- 重放范围：FQ seed1 的 2K/5K forecast 与 no-forecast；YC seed1 的 2K forecast 与 no-forecast。
- 独立 seed：FQ seed2，forecast/no-forecast 各做一次 2K smoke，固定相同 seed 和相同站点范围。
- FQ seed2 的 5K 只有在 2K 两个配对 smoke 均通过且没有全零动作坍缩时才允许另行决定；本轮不自动跑 5K。
- 显式设置共享引擎隐藏变量 `forecast.engine.base03222.SEED=2`，并将其写入结果清单。

## 指标

- 产量：十年平均 `final_grnwt`。
- 水分利用效率：`WP_ET = YPEM × 0.1`；若 `YPEM` 不可用，则用 `HWAM / (ETCP × 10)`，`ETCP` 单位为 mm。
- 氮肥偏生产力：`PFP-N = YPNAM`；零施氮时记为 NA。
- 同年、同 checkpoint、同 seed 配对差值：forecast − no-forecast。
- 记录动作序列数、全零动作比例及 replay 与原始 daily CSV 的产量/灌溉/施氮闭合情况。

## 执行顺序

1. 先做配置、模型路径、年份、站点输入和 seed 审计。
2. 串行完成冻结 checkpoint 的 `WP_ET` replay；不得并行启动 DSSAT。
3. 运行 FQ seed2 forecast/no-forecast 2K smoke，并检查正式 gate、动作非全零、结果文件和显式 seed。
4. 生成逐年表、policy 汇总、配对 delta、reproducibility/gate 审计和本记录。

## 判定门槛

- `WP_ET` replay：Summary.OUT 可读，ETCP > 0，产量/灌溉/施氮与 daily CSV 闭合。
- FQ seed2 smoke：两个策略均完成；模型和清单 seed 均为 2；至少出现一个正灌溉或正施氮动作；无全零策略坍缩。
- 只有通过上述门槛，才讨论 FQ 天气预报相对 no-forecast 是否具有跨 seed 稳定优势。

## 禁止事项

- 不运行 10K、25K、50K、75K 或 100K。
- 不覆盖 174–175、172–173 的原始输出。
- 不把没有 `WP_ET` 的 yield/PFP-N 小幅优势写成水分利用效率优势。
