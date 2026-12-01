# 下一步 Prompt：HL seed5 2014 runtime trace 只读诊断

## 目标

使用 HL seed5 已完成的 100K checkpoint，在 2014 独立验证年做一次单 episode runtime replay，定位年内 DAP `5→1` 与 DAP7→8 施氮间隔异常究竟来自评估器 DAP、wrapper 状态、底层 DSSAT history、mask/predict/step 还是日志字段口径。

## 当前冻结基线

- checkpoint：`benchmark_results/8hl05_hl_seed5_8seed/models/HLA/HLA_half_split_stress_aware_maskableppo_seed5_ckpt100000.zip`
- seed：5；站点：HLA；年：2014。
- 历史天气 `.WTH`、IC、训练/验证年份、reward、4×4 action grid 和 action mask 均沿用该 formal run 的有效配置。
- 最短施氮间隔为 7 天；HLA seed5 的 runner seed override 必须保持 5。

## 执行约束

- 只读使用现有 checkpoint、冻结配置、现有 2014 输入和旧逐日日志；只新建本诊断的脚本/产物。
- 不训练、不微调、不写回/覆盖 checkpoint、原配置、源码、旧日志或评估输出。
- 不改 reward、action mask、动作空间、IC、天气输入、训练/验证年份及历史天气来源；不生成 WGEN。
- 不停止、重启或更改已有 Docker/WSL/系统服务或其中其他任务。仅当已经运行的项目容器空闲且依赖可导入时，才用 CPU、单进程、单环境运行 2014 episode；否则停止动态执行并报告原因。
- runtime 的 DSSAT/中间输出目录必须指向本诊断的全新目录，不能覆盖 formal run 文件。正式环境配置中除输出路径外不得变更任何有效参数。
- 开始前确认诊断输出路径不存在；若已存在，改用新的唯一 attempt 子目录，不覆盖已有证据。

## Trace 内容

每步 `predict` 之前记录原始行号、日期、episode step、评估器 observation DAP、wrapper `_dap()` 和 `last_obs_dict.dap`、底层 `unwrapped.history` 最近 observation 的 DAP、decision-time `last_irrigation_dap` / `last_fertilization_dap` / 累计灌溉和 N、完整 16-bit mask、请求 action index 和剂量。每步 `step` 之后记录 wrapper 实际 action index、`mask_forced_noop`、安全 clipping/trigger、实际水氮剂量、累计水氮、post-step mask、wrapper 与 underlying history DAP、terminated/truncated/done。

特别核对第一次年内 DAP `5→1` reset 前后，以及现有日志 DAP7→8 的施氮事件。逐行与 `HLA_2014_seed5_ckpt100000_daily.csv` 对比 observation/DAP、请求/执行 action index、剂量、累计水氮和 done；报告首个差异。

## 输出

将 trace CSV、哈希与有效配置元数据 JSON、终端日志、简明 `findings.md` 和独立只读运行脚本保存在 `results/hl_seed5_runtime_trace_2014/attempt_20260929_03/`。`attempt_20260929_01/` 和 `attempt_20260929_02/` 留存了两次未进入模拟的预检失败；不要覆盖。明确 runtime replay 是否成功、是否逐步复现原 action sequence、mask 在 decision time 是否允许请求动作、wrapper 状态是否与 underlying history/log 一致、首个差异位置及其证据边界。不得据此自动修改或重训。

## 停止条件

仅运行一次 2014 episode，完成后立即停止。遇到已有任务占用、资源异常、输入/checkpoint/hash 不符、episode 非预期无限运行或写入边界无法保证时，安全停止本诊断并保存失败证据；不得停止任何其他任务。本任务不处理其他 seed/FQ、随机天气或后续实验。
