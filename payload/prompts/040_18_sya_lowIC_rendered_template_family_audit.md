# 040_18 SYA rendered template IC 来源家族审计

## 背景

040_17 发现 040_13 的 high-yield PPO 结果不能在当前 lowIC 输入下闭合。用户进一步指出：lowIC 第一次修改后并没有再次修改，因此不能简单归因为“后来 lowIC 漂移”。

## 目标

把临时核查固化为正式审计：扫描 040 系列 SYA2014 rendered input，判断每个任务渲染出的 IC 更像 origin 还是当前 lowIC。

## 判定

- 若模板包含 `SH2O .14 / .12 ...` 等当前 lowIC 特征，标记为 `LOWIC`。
- 若模板包含 `SH2O .27 / .24 ...` 等 origin 特征，标记为 `ORIGIN`。
- 若无法识别，标记为 `UNKNOWN`。

## 输出

- 任务级 family 汇总表；
- rendered 文件级 family 表；
- 中文记录。

## 用途

用于确定返工边界：哪些 040 结果可信地使用了 lowIC，哪些任务名虽含 lowIC 但实际渲染回 origin。
