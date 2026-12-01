# 004_14 YC 75 vs 105 mm retraining behavior diagnosis

## 任务目标

只使用 004_05 canonical early cap=75 mm 与 004_13 early cap=105 mm 已有的训练记录、评估 episode、action traces、checkpoint 清单和 provenance，解释 105 mm 重训练为何总体下降，并判断是否有足够证据结束 early-cap 调参支线。

## 严格边界

- 只读 004_05、004_13 的既有产物；所有新文件仅写入本任务 prompt、脚本、结果和报告路径。
- 不训练 PPO，不加载/评估 checkpoint，不运行 DSSAT，不做 evaluation/replay。
- 不改模型、reward、mask、observation、超参数、动作空间、天气、DSSAT 或 canonical 配置。
- 不覆盖 004_05 或 004_13 的任何文件。
- 文件缺失就记录 unavailable，不得通过重跑补齐。
- 报告事实、描述性行为关联和因果机制时分开表述；不得 cherry-pick。

## 分析内容

1. 严格配对 seeds 0–7，分别在 observed 2014–2023、held-out WGEN 1081–1100 计算逐 seed 均值、105−75 差值，以及每个 seed 对组均值变化的贡献。
2. 用 paired episode 表列出每个 seed-year/weather episode 的产量变化、投入、效率、reward 和管理事件变化；标识 N=0、very-low-input、yield-collapse、显著减产 episode。
3. 重读成对 action traces，汇总正施灌/施氮 DAP 与剂量、early DAP≤30 投入、事件数、non-zero management days、no-op rate、动作多样性和唯一 schedule。
4. 复核 seed-domain phenotype 与跨域一致性；very-low-input 沿用 seed-domain mean I≤75 mm 且 mean N≤80 kg/ha；yield-collapse 沿用 observed mean yield<6500 kg/ha 且同时满足 very-low-input。episode-level flags 使用相同阈值，但明确标为 episode-level 描述性筛查，不等同于原 seed phenotype。
5. 仅汇总已有 training_episode_summary 的训练过程轨迹。检查 checkpoint 文件清单，但不得加载 checkpoint。若没有阶段性 checkpoint evaluation，training_stage_evidence 必须为 INSUFFICIENT。
6. 报告 action mask 的机制限制：如果 trace 只记录实际动作而不含 raw argmax/mask，就不得声称观察到被 mask 拦截的偏好或因果链。

## 输出

- src/run_004_14_yc_75_vs_105_retraining_behavior_diagnosis.py
- results/yc_random_weather_ppo/004_14_yc_75_vs_105_retraining_behavior_diagnosis/
- docs/yc_random_weather_004_14_75_vs_105_retraining_behavior_diagnosis.md
- 结果目录包含来源哈希、逐 seed/domain 配对表、seed contribution、episode phenotype、action behavior、training trajectory、checkpoint inventory、图表和机器可读结论。

## 执行命令

    python src/run_004_14_yc_75_vs_105_retraining_behavior_diagnosis.py

此脚本只做文件读取与后处理。若宿主环境缺少 TensorBoard parser，先记录 event 文件 inventory；不安装依赖。可在已存在的项目容器中只读提取紧凑 TensorBoard 标量摘要：

    docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_004_14_yc_75_vs_105_retraining_behavior_diagnosis.py --tensorboard-only

若挂载 I/O 持续缓慢，停止这项可选解析并标注 unavailable，不影响主诊断；禁止运行 checkpoint evaluation。
