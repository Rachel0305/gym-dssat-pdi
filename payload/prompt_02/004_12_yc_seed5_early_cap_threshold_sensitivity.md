# 004_12 YC seed5 early-cap threshold sensitivity

## 目标

在固定 YC RANDOM_WEATHER_WGEN seed 5 的 100K checkpoint 下，比较 early cumulative irrigation cap 为 75、90、105、120、∞ mm 时的 2014–2023 闭环 evaluation-only 表现。主要问题是：是否存在比 75 mm 更好的水–氮–产量折中阈值。

本任务是固定 checkpoint 的 mask 反事实敏感性分析，不是训练实验，也不把结果直接升级为 canonical mask 修改结论。

## 执行范围与冻结条件

- 75 mm 复用 004_07_02/004_11 已核验的正式 canonical episode 结果；∞ mm 复用 004_11 的 `B_no_early` 完整十年结果。
- 仅新跑 90、105、120 mm，各自对 2014–2023 完整 episode 从起点开始 evaluation-only rollout。不得替换单个动作后沿用旧轨迹。
- 三组新 rollout 使用同一 seed 5 100K checkpoint、同一 2014–2023 observed weather、同一环境与确定性 policy 推理。
- 唯一变量是 DAP≤30 的累计灌溉上限；DAP≤30 时累计灌溉不得超过对应阈值。early cap 阈值不影响该时段以外的累计水量。
- 冻结 mid cap=150 mm (DAP≤60)、DAP 窗口、I/N 7-day interval、season I=240 mm / N=250 kg/ha、daily limits、late reserve/pre-late cap=195 mm、动作集合与顺序、observation、reward、DSSAT/runtime、soil、weather、evaluation seeds 及所有其他配置。
- 只允许对 runtime wrapper 所依赖的 early-cap 常数作进程内临时覆盖；不可编辑、覆盖或备份改写任何 canonical config、训练脚本、reward、wrapper、weather 或模型文件。
- 无训练、无新 seed、无 PPO/DSSAT 配置修改；不 commit、不 push。

## 运行与资源安全

- 先对 90、105、120 各跑 2019 smoke episode；每个 smoke 完成且通过闭合/哈希/动作/内存检查后，再继续其余年份。已完成 smoke 本身纳入正式结果，不能重复浪费算力。
- 串行运行，一次只保留一个模型和一个 DSSAT 环境，CPU 推理，缓存年份数为 1。逐 episode 记录 process-tree RSS，硬上限 2048 MiB；达到上限立即停止且保留日志与已完成证据。
- 新结果写入 `results/yc_random_weather_ppo/004_12_seed5_early_cap_threshold_sensitivity/attempt_01/`，若路径已存在则不得覆盖，改用新的 attempt 目录并同步记录。
- 每个新增年度需验证 2014–2023 输入 WTH/template SHA256 与固定正式 evaluation 输入完全相同；策略执行剂量需与 action trace、MgmtEvent.OUT 和 Summary.OUT 闭合；要求 ETCP 可用。

## 输出

- 本 prompt、独立可复现执行脚本、中文 Markdown 实验记录。
- 逐年 × 阈值 CSV、与 75 mm 的逐年差异 CSV、每步 action/mask trace、管理事件表、输入与 checkpoint/config provenance JSON、执行 manifest、日志。
- 按历史风格生成逐年 Yield/I/N/WP_ET/common reward 对比图，以及十年均值 Yield–I–N trade-off/Pareto 图。

## 分析与结论口径

- 核心资源—产量 Pareto 目标：最大化 yield，最小化 irrigation，最小化 nitrogen；重复 objective triples 先去重，再标记真实 nondominated 点。
- 同时报告每年 Pareto 状态、十年均值及变异；WP_ET、PFP_N、common/canonical reward 作为辅助效率/目标指标，不得静默替代核心三目标。
- 报告哪些阈值被 75 mm 在三目标上支配、哪些与之互不支配、产量变化是否值得额外 I/N，以及逐年表现是否一致。若前沿有多个候选，不宣布唯一最佳阈值。
- 明确说明固定 checkpoint 在不同 mask 下的闭环反事实不能预测使用新 mask 重新训练后的 PPO，也不足以单独批准正式 mask 变更。
