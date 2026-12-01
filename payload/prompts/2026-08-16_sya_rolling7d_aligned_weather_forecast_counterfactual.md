# 138_00 SY 滚动 7 天完美天气预报与 DSSAT 同步反事实

## 目的

验证导师提出的严格问题：如果 PPO 每天都能看到“从明天开始的未来 7 天完美天气”，并且 DSSAT 同时使用同一份天气轨迹，天气信息是否会让 PPO 改变灌溉/施氮动作。

本轮是只读验证，不重新训练 PPO。每个决策日的循环必须是：

1. 读取当前 DSSAT 状态；
2. 用当前情景天气构造 date+1 至 date+7 的滚动窗口（不包含当天）；
3. PPO 选择一次动作；
4. DSSAT 前进一天；
5. 下一天重新计算新的 7 天窗口。

## 固定条件

- 站点：SYA/SY，originIC；seed=0。
- 只加载已存在的 SY rolling-7d PPO 2K、10K checkpoint；不训练、不续训。
- 年份：2017、2019、2023；天气情景：real、rain_half、rain_double。
- DSSAT WTH 和追加到 observation 的 forecast 必须来自同一个 rendered WTH 副本；源 `.WTH` 不得改写。
- 16 格动作保持 `[0,15,30,45] mm × [0,40,80,120] kg/ha`；保持原 safety mask 和 linked-management。
- 不启用 native DSSAT automatic irrigation；不使用 `dssat_auto_external_n`；不把自动灌溉叠加到 PPO。
- 不做 nested oracle，不把本轮结果写成 PPO 已经优于基线；本轮只回答天气是否引起动作差异以及状态/产量是否随之改变。

## 必须保存

- 每日轨迹：DAP、日期、情景、7 天窗口起止日期、窗口降雨、动作、请求/安全动作、mask、swfac、nstres、grnwt、topwt、累计灌溉和 N。
- rendered WTH 路径、SHA-256、修改行数、源 WTH SHA-256，证明源文件未改动。
- 每个 model × year × scenario 的终点产量、灌溉、N、动作 signature、合法性和 request→safe mismatch。
- 尝试保存 DSSAT `Summary.OUT` 并解析 ETCP、YPEM、YPNAM、WP_ET、PFP_N；若 snapshot 或 ETCP 无效，明确写 unavailable，不允许用不完整 CSV 推算。
- 对 real 与两个降雨反事实按相同 model/year/DAP 比较：状态变化、滚动 forecast 变化、动作变化率和终点产量差异。

## 闸门与停止规则

- 先在 `nifty_taussig` 内用 `/opt/gym_dssat_pdi/bin/python --dry-run`；随后只运行一个模型 × 一个年份 × 三个天气情景 smoke。
- smoke 必须满足：forecast 日期每天滚动且排除当天；forecast 与 rendered WTH 的降雨一致；所有动作在 16 格且 mask 合法；request→safe 和 safe→DSSAT mismatch 为 0；源 WTH hash 不变；Summary.OUT 可读或被明确标记缺失。
- smoke 未通过时停止，不运行完整 18 条轨迹。
- 完整运行保持单进程、串行、CPU；禁止 25K/50K/75K/100K 训练和任何大规模 oracle。
- 若状态变化但动作不变，结论应写成“天气通过 DSSAT 状态传递，但当前 PPO 没有把它转成管理变化”；若动作变化但产量变差，也不能称天气预报有益。
