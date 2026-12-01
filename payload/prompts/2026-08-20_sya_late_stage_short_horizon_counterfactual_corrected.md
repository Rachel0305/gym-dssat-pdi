# Task 181 corrected：SYA 后期 7/14 天动作反事实 rollout

## 修正原因

初始预注册目标为 DAP 96/110。真实重放显示 PPO 在 DAP 104 灌溉 45 mm，因此 DAP 110 决策前受 7 天最小灌溉间隔约束，只有 no-op 合法。初始运行按 gate 停止，没有绕过 mask。corrected 运行将第二个目标日顺延到 DAP 111，使 `I=0/15/30/45 mm，N=0` 四个动作均可比较。

## 实验问题

在籽粒增长阶段，目标日一次灌溉的 7 天和 14 天后续效果是否随 6 个天气情景而改变？

## 固定条件

- task 177 PPO checkpoint 2000；6 个 2005 年天气情景。
- 目标 DAP 为 96 和 111；horizon 为 7 和 14 天。
- 每个候选动作从同一个重放状态出发；目标日之后统一 no-op。
- 不训练，不改 reward、观测、天气、action mask、动作网格、品种、土壤或管理参数。

## 可展示运行过程

主实验逻辑保留在 `src/run_181_sya_late_stage_short_horizon_counterfactual.py` 的线性 `run()` 中。corrected 文件只负责把目标日和输出目录改为 DAP 96/111；终端逐分支打印进度，每完成一条分支即刷新 partial CSV。

## 判断

- 比较每个候选动作的 7/14 天累计 reward、GRNWT 增量、SWFAC/NSTRES 和相对 no-op 的边际效果。
- 比较每个天气情景与 original 的最优动作和完整动作排序。
- 结果只代表固定后续 no-op 的短时域边际效应，不代表整季最优策略。
