# YC PPO Original seed1 RNG0 completion

本报告记录 prompt 021 对 019/020 缺失的 RNG0 CONTROL continuation 所做的补齐尝试。结果未到达 100K，因此没有把部分轨迹当作完整实验，也没有更新 5-RNG 的 collapse 分母。

## Scope and contract

- 目标仅为补完 019/020 的第 5 条 CONTROL 轨迹 RNG0。
- 这不是 KL-GUARD 实验，不是新的 intervention，也不是 hyperparameter test。
- 原始起点为 `benchmark_results/222YCA_O1_yc_v1_original_seed1/models/YCA/YCA_half_split_stress_aware_maskableppo_seed1_ckpt75000.zip`，`num_timesteps=75000`。
- 起点 checkpoint SHA256：`136180f604b58bcfe612909948db516c4aa00733041653f8b168542fc47f0141`。
- 从原始 75K 重新开始，continuation RNG=0；没有从旧的 85K 部分 checkpoint 接续，因为原始 RNG state 未保存。
- 使用 `target_kl=None`，没有 KL guard、entropy/clip/lr/GAE/gamma/network 修改。
- observation、reward、action space、mask、灌溉/施肥约束、训练年份、IC、cultivar 与 PPO hyperparameters 均未修改；没有跳过 YCA 2011，也没有替换 weather year。
- 新增的 `src/run_yc_ppo_seed1_rng0_completion_021.py` 仅为隔离执行与证据记录脚本；正式 PPO/DQN/DSSAT 代码未修改。

## 1. YCA 2011 minimal infrastructure recheck

复核使用原始 YCA 2011 输入与同一 protocol，分为三个独立子进程：

| stage | status | exit_code | floating_point_exception | notes |
|---|---|---:|:---:|---|
| environment_reset | PASS | 0 | False | observation shape `(22,)` |
| dssat_launch | PASS | 0 | False | temporary folder present |
| first_step_serving | PASS | 0 | False | mask size 16; selected action 0; step arity 5 |

证据：`results/yc_ppo_s1_rng0_dssat_2011_recheck.csv`，复核 manifest 为 `benchmark_results/021_yc_ppo_seed1_rng0_completion/recheck_manifest.json`。

结论需要区分两个层次：最小 base probe 本身没有复现 FPE；但完整 continuation 在同一 YCA 2011/dscsm048 路径再次复现了 FPE，并因此无法到达 100K。

## 2. RNG0 continuation result

RNG0 已从同一个原始 75K checkpoint 启动，并生成 80K、85K 两个部分 checkpoint；在后续训练阶段再次遇到 YCA 2011 的 DSSAT native failure：

- FPE 日志：`benchmark_results/021_yc_ppo_seed1_rng0_completion/isolated/rng0/runtime/logs/YCA/YCA_2011_YCA_2011_032_22_train.log`
- 日志记录时间：`2026-09-13 17:23:43 +08:00`
- 具体原因：`Program received signal SIGFPE: Floating-point exception - erroneous arithmetic operation`，随后 `Floating point exception (core dumped)`。
- 最后写入的 TensorBoard scalar step：`87384`。
- 已生成但不完整的 checkpoint：
  - `benchmark_results/021_yc_ppo_seed1_rng0_completion/isolated/rng0/models/YCA/yc_ppo_s1_control_rng0_ckpt80000.zip`
  - `benchmark_results/021_yc_ppo_seed1_rng0_completion/isolated/rng0/models/YCA/yc_ppo_s1_control_rng0_ckpt85000.zip`
- 训练失败记录：`benchmark_results/021_yc_ppo_seed1_rng0_completion/training_failure_manifest.json`。
- 已从该次 TensorBoard 事件文件记录失败前缀：`results/yc_ppo_s1_control_rng0_training_metrics_retry.csv`，并标注为 `INCOMPLETE_TRAINING_PREFIX`；对应记录 manifest 为 `benchmark_results/021_yc_ppo_seed1_rng0_completion/observed_fpe_manifest.json`。

RNG0 没有 90K、95K、100K checkpoint，因此：

- RNG0 从 75K 完整到 100K：**NO**。
- RNG0 collapse：**unknown / insufficient evidence**；预注册 collapse 规则需要 100K mean yield，当前无法计算。
- 021 的部分 checkpoint 与失败日志均保留，未被覆盖、未用于 5-RNG 完整统计，也未被用作下一次起点。

## 3. 5-RNG summary decision

由于 RNG0 未完成到 100K，prompt 要求的“完整 5 条”条件不满足。本轮没有更新以下两个现有汇总文件，它们仍保留 020 的“4 条完整 + RNG0 部分前缀”状态：

- `results/yc_ppo_s1_control_multirng_reproducibility.csv`
- `results/yc_ppo_s1_control_multirng_late_update_summary.csv`

因此完整 5-RNG 的 `collapse_count`、`collapse_rate`、100K yield mean/SD/min/max 均为 `unknown / insufficient evidence`。已完成子集的旧证据仍为 RNG1 non-collapse、RNG2 collapse、RNG3 non-collapse、RNG4 non-collapse，但不能把该 4/5 状态改称完整 5-RNG 结论。

## 4. Late-KL check

由于 RNG0 没有 90K–100K 训练日志和完整 validation，本 prompt 要求的“补齐 RNG0 后”的 collapsed vs non-collapsed late-window comparison 未执行，结论为 `unknown / insufficient evidence`。没有由部分 87,384-step 前缀推断 95–100K 行为，也没有做因果解释。

## 5. Attempt provenance and preservation

之前 020 的 RNG0 失败尝试没有删除，仍保留在：

- `benchmark_results/020_yc_ppo_seed1_multirng_control_screen/failed_attempts/`

本次 021 retry 的输出另行隔离在：

- `benchmark_results/021_yc_ppo_seed1_rng0_completion/`

两次失败证据均包括可用的日志、TensorBoard/partial checkpoint 或 manifest；失败 attempt 被保留，并明确从最终完整分母中排除。021 没有覆盖 020 的 partial result，也没有重新使用 85K partial checkpoint。

## Required answers

1. YCA 2011 minimal infrastructure probe 是否复现 FPE？**NO**；三个 base probe 阶段均 PASS。但完整 RNG0 continuation 在相同 YCA 2011/dscsm048 路径**再次**复现 SIGFPE。
2. RNG0 是否从 75K 完整跑到 100K？**NO**。
3. RNG0 是否 collapse？**unknown / insufficient evidence**。
4. 完整 5 条中的 collapse_count？**unknown / insufficient evidence**。
5. collapse_rate？**unknown / insufficient evidence**。
6. 补齐 RNG0 后 late `approx_kl` 是否仍与 collapse 同向？**unknown / insufficient evidence**。
7. 最终决策：**RNG0_INFRA_FAILURE_REPRODUCIBLE**。这里的“可复现”指相同 infrastructure failure 再次阻断完整 continuation 到 100K；不把成功的最小 base probe 与失败的完整 continuation 混为一谈。

本轮停止。没有启动 KL-GUARD、RNG5+、阈值修改、PPO 调参、YCA 2011 跳过、科学输入修改、额外 seed/site 或 Augmented 实验。

YC_PPO_SEED1_RNG0_COMPLETION_INCOMPLETE
