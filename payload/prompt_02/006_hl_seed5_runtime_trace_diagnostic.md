# 下一步 Prompt：HL seed5 7 天施氮间隔只读诊断

## 目标

只诊断 HL seed 5 的 100K checkpoint 在 2014 验证年记录的施氮间隔异常，并核对 DAP 与 action-mask 记录口径。现有输出显示 DAP 2 和 DAP 8 均施氮 120 kg/ha（相差 6 天），但有效配置要求施氮至少间隔 7 天；两行 `mask_forced_noop=False`。现有逐日 CSV 没有保存决策前的 `last_fertilization_dap` 和 action mask。

## 冻结边界

- 只使用现有 HL seed5 100K checkpoint、其冻结配置、现有 2014 验证输入和现有日志。
- 不训练、不微调、不更新 checkpoint；不评估其他年份或 seed。
- 不修改 reward、action mask、动作空间、IC、站点天气、训练年份或任何原有配置/脚本/结果。
- 不生成 WGEN 天气，不绕过任何 smoke gate，不停止任何现有任务。
- 所有新建产物必须放进独立目录 `results/hl_seed5_mask_diagnostic_2014/`，不得覆盖已有文件。
- 不安装软件，不启动或修改 Docker、WSL、系统服务。若 DSSAT runtime 不可用，停止动态重放并明确标为受环境限制；继续完成不需要 DSSAT 的静态代码/日志诊断。

## 执行步骤

1. 核对 seed5 100K checkpoint 路径和 SHA-256、HL seed5 冻结配置、2014 日志、有效施氮最短间隔值及 mask 实现来源。
2. 若当前 DSSAT runtime 已经可用，以 CPU、单环境、单个 2014 episode 重放现有 100K checkpoint。每个 step 在调用 `predict` 前记录：原始行序、日期、评估器 observation 的 DAP、wrapper `_dap()`/`last_obs_dict.dap`、底层 `history` 中的 DAP、决策前上次施氮 DAP、间隔差、配置要求的最短间隔、完整 16-bit action mask、PPO requested action index、动作剂量、`mask_forced_noop`、safety clipping、累计水氮、实际水氮剂量和决策后上次施氮 DAP。特别捕获第一次 DAP `5→1` 回退前后状态（现有日志标为 `done=False` 且累计量未重置），以及 DAP7→8 的 mask。与已有 2014 action sequence 逐日核对，报告首个差异。
3. 若 runtime 不可用，以原 `LateIrrigationReserveMaskWrapper` 实现和现有逐日 CSV 做可复核的离线状态重建；明确这是“日志重建”，不能称为 runtime replay。必须使用 HLA runner 的实际配置加载链（`042_10.patch_base_module` → `040_36.load_config`）得到有效 `action_safety`，不能把输出目录中未派生的基础 YAML 当成有效配置。逐行由上一行安全动作更新状态，同时核对同年 DAP 回退、累计水氮是否重置、记录的 post-step `mask_valid_action_count` 与下一行决策前 mask 的一致性。分别报告年内 DAP 回退和年度文件连接处回退。
4. 输出 `trace_or_reconstruction.csv`、`metadata.json`、`findings.md`。结论只区分：mask 在决策前允许/拒绝、wrapper 状态是否匹配日志、runtime replay 是否执行、是否复现原 action sequence。证据不足时保持未决。

若第一轮重建发现配置快照不是 runner 的有效派生配置，保留初版并标注为 superseded，在不覆盖旧证据的前提下生成 `*_v2` 产物，改用实际加载链重算。

## 停止条件

一次 2014 episode 完成或 runtime 明确不可用后即停止。本任务不修复代码、不补跑 seed、不处理 FQ seed7、不开展随机天气实验，也不触发 `005` 的提交或推送要求。
