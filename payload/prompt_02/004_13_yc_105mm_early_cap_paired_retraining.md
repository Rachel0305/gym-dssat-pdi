# 004_13 YC 105 mm early-cap paired retraining experiment

## 目标

用 seed 0–7 配对检验：将 YC RANDOM_WEATHER_WGEN PPO 的 DAP≤30 累计灌溉上限从 canonical 75 mm 调至 105 mm 后，从头训练 100K 是否能更稳定地获得产量—灌溉—施氮综合表现。不得预设 105 mm 更好，也不得事后挑 seed。

## 处理组与对照组

- Treatment：early cap=105 mm；PPO seeds 0–7；每个 seed 从头训练 100,000 requested steps，不得从既有 checkpoint 续训。
- Control：early cap=75 mm；不训练；复用 results/yc_random_weather_ppo/004_05/ 的 seeds 0–7 checkpoints、正式 episode/action 结果和 manifests。
- Control 的只读 evaluation replay 仅用于逐 episode 复核旧正式结果并补齐旧数据未留存的 Summary.OUT/ETCP 指标；不得重训或改动旧结果。若重放与 004_05 正式 episode/action 不一致，需单独标记，不能静默替换 control。
- 配对为同 PPO seed：75-seed0 对 105-seed0，依此至 seed7。

## 冻结项

除 DAP≤30 early cumulative irrigation cap 外，均严格复用 004_05 canonical YC RANDOM_WEATHER_WGEN：WGEN training weather schedule seed 64004、weather pool 1001–1080、episode schedule、observation、reward、action grid、PPO 超参数/网络、mid cap 150 mm、late/pre-DAP90 cap 195 mm、I/N 7-day interval、season I240/N250、daily limits、DSSAT/runtime、100K 预算与 evaluation protocol（observed 2014–2023、held-out WGEN 1081–1100）。

105 mm 只在本实验 Python 进程内临时覆盖 wrapper 常数；canonical 75 mm 配置、wrapper 源码、DSSAT、004_05 checkpoints/CSVs 均只读。训练模型从空白初始化，不加载任何已有 PPO checkpoint。

## Smoke gate

正式训练前必须依次通过：

1. 004_05 canonical source/input/schedule/config/hash preflight。
2. Runtime mask probe：累积 I=75 mm、DAP≤30 时，I30 的合法性在 105 mm 下开启、在 canonical 75 mm 下关闭；所有因 override 新开启的动作均仅由 early cap 差异解释，其余 mask 合同一致。
3. seed0 从头做 432-step WGEN smoke，实际 early cap=105；训练 checkpoint 能保存并重新加载。
4. smoke checkpoint 在 2014 observed 与 held-out WGEN seed1081 完成 deterministic evaluation；检查 runtime weather/input hashes、Summary.OUT/ETCP、剂量闭合、reward 重建和 process-tree RSS<2048 MiB。

任一项失败即停止，不启动正式 8-seed 训练。Smoke 不纳入 seed-level 性能统计。

## 正式运行

- smoke 全过后立即串行训练 0–7。一次只运行一个 PPO/DSSAT 环境；RSS 硬上限 2048 MiB；每个 seed 的 episode log、checkpoint 25K/50K/75K/100K、training config、manifest、progress evidence 逐步保存。
- 失败时保留该 seed 的所有文件；不得覆盖或重跑已完成 seed。重启执行器时只允许校验并复用本 004_13 attempt 已完成 seed，未完成 seed 默认停止等待审查。
- 全部训练 QC 通过后，对 treatment 与复用的 control 做同 protocol 观察年/held-out WGEN evaluation。每个 episode 保存 action trace 与 DSSAT Summary/PlantGro/SoilWat/Weather/MgmtEvent 快照，以取得 WP_ET/PFP_N 和管理行为。

## 分析口径

- 逐年及 seed-paired 比较 yield、irrigation、N、WP_ET、PFP_N、common reward、canonical reward 与 management action schedule。
- common reward 统一按 0.158*yield - 1.1*irrigation - 1.58*N 计算；canonical reward 取冻结 PPO evaluation 的实际累计 reward。WP_ET/PFP_N 必须由匹配最终 yield 的 Summary.OUT 行及正式 ETCP 计算。
- 不捏造一个事后加权总分。对每 seed、每 domain 报各指标差值；“水—氮—产量综合占优”定义为 yield 不低、I/N 不高且至少一项严格改善的三目标 Pareto dominance，并另报 reward 方向。Observed 和 held-out 分开呈现，再报告两域是否方向一致。
- archetype 相关比较明确量化规则：very-low-input phenotype 为域均值 I≤75 mm 且 N≤80 kg/ha；yield-collapse phenotype 为 observed 十年均值 yield<6500 kg/ha 且满足上述低投入条件；fixed-N240 phenotype 为至少 80% episode 的 season N=240 kg/ha。另复用 004_05 预先固定状态行为 archetype 作为参考时，必须说明 mask 差异限制，不跨不同 legal mask 直接比较 raw action probabilities。
- 报告 8 个 seed 全量配对，不 cherry-pick；说明结果支持整体分布改善、少数 seed 改善、mixed 或无改善。固定年份集已参与既有研究，不宣称独立外部验证。

## 输出与保护

- Prompt：prompt_02/004_13_yc_105mm_early_cap_paired_retraining.md
- Runner：src/run_004_13_yc_105mm_early_cap_paired_retraining.py
- 独立结果：results/yc_random_weather_ppo/004_13_yc_105mm_early_cap_paired_retraining/
- 中文记录：docs/yc_random_weather_004_13_105mm_early_cap_paired_retraining.md
- 包含逐 seed checkpoint/log/manifest、paired CSV、管理/action CSV、summary 指标、图、输入与源码哈希。
- 不 commit、不 push；不覆盖 004_05 或任何已有训练/评估证据。
