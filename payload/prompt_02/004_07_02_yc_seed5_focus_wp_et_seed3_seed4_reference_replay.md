# 004_07_02：YC seed 5 优先验证与 seed 3/4 端点参照

## 目标

按已同意的候选口径，优先验证 Random-weather PPO seed 5 是否兼顾高产和节水；保留 seed 3（低投入/high common reward）和 seed 4（高产/高投入）作为两端参照。三个模型均保持固定 checkpoint，分别用于完整 2014–2023 验证年，不按年份更换模型。

关键缺口是这三个 seed-year 的精确 DSSAT `Summary.OUT/ETCP` 和 `WP_ET`。先检查可复用输出；不存在时才做 evaluation-only replay。

## 资源与安全门槛

- 不训练、不调参、不修改 PPO、reward、action、mask、weather、DSSAT、基准。
- 不并行。单个 DSSAT episode 串行执行；模型使用 CPU。
- 第一步仅做 seed 5 / 2019 一个完整 episode 的 smoke，确认 checkpoint、逐年 yield、管理总量、`Summary.OUT/ETCP` 可闭合。
- smoke 必须与已有正式 episode 的 yield 在 1 kg/ha 内一致，灌溉/N 总量与 episode 及 Summary.OUT 相符，且 ETCP 为有效正数；任一条件失败即停，不跑其余年份。
- smoke 通过后才进行 seed 5、3、4 各自完整十年回放；复用 smoke 结果，不重复计算该 seed-year。执行顺序 seed 5、3、4。
- 运行时设置 RSS 软/硬守门，进程树超过 4096 MiB 立即停止并保留日志/当前快照；不得提高 Docker/系统内存限制。
- 每次回放结束立即保存 `Summary.OUT`、`PlantGro.OUT`、`SoilWat.OUT`、`Weather.OUT`、`MgmtEvent.OUT` 等必要 DSSAT 原始快照；输出必须写入新的专属目录，不能覆盖 004_05 或旧图目录。
- 不从 daily CSV、灌溉、biomass 等估算 ETCP/WP_ET。按项目已有 Summary.OUT 解析口径计算并记录公式/匹配行。
- 如果发现已有新目录/部分回放，拒绝覆盖；保留失败证据，不自动清理、不自动重跑。

## 对照与输出

与四基准使用 055_03 season summary 和 snapshots 的正式数据，对 seed 3/4/5 逐年比较：yield、灌溉、N、`PFP_N`、`ETCP`、`WP_ET`、055_03 common reward、PPO canonical reward（单列）、动作天数/剂量。基准统一口径，common reward 与 canonical PPO reward 不混排。

新增专属输出目录，例如 `results/yc_random_weather_ppo/004_07_02_seed345_etcp_replay/`，至少保存 smoke/formal manifest、每 seed-year replay summary、原始 Summary.OUT 快照、日志和 provenance/hash；生成：

- `seed345_validation_wp_et_comparison.csv`
- `docs/yc_random_weather_004_07_02_seed345_wp_et_replay.md`

报告回答：seed 5 相比 seed 3/4 是否是更好的高产-节水折中；是否实际改善 `WP_ET/PFP_N`；每年结果是否稳；何年仍失败；是否值得把 seed 5 放在下一轮候选首位。明确 2014–2023 已被用作 seed 筛选/比较集，不能当成无偏独立确认集。

## 执行记录

新增独立 evaluation-only replay 脚本。先生成并核验 smoke 结果，达到所有通过门槛后再跑完整三 seed。若无法在现有冻结执行链中不改模型/输入实现精确 replay，则停止并报告阻塞点，不自行近似。验证快照数/CSV 行数/seed-year 完整性、episode endpoint 闭合和内存峰值；不 commit、不 push。
