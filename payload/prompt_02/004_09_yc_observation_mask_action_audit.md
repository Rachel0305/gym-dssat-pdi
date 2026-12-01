# 004_09：YC 固定 PPO observation-mask-action 链路审计

## 目标

基于 004_05 固定的 random-weather PPO seed 3、4、5（100000-step checkpoint），在 YC 站 2014–2023 每个验证年审计完整决策链：

> 决策前环境 observation → policy 实际输入 → 未加 mask 的 logits/probabilities → 当步 action mask → 加 mask 后 logits/probabilities → deterministic chosen action。

重点回答 seed 5 十年 schedule 完全相同的原因更符合哪一种：

1. observation 在共同 DAP 上本身几乎不变，或水分/天气信息进入得晚；
2. observation 有差异，但合法动作 mask 限制了策略可选响应；
3. observation 有差异、合法替代动作存在，但 policy 仍高度偏向同一动作；
4. policy 分布随 observation 改变，只是离散动作 argmax 没跨过边界。

目标是解释每年决策与响应，不要求策略跨年执行相同 schedule，也不评判 schedule 相似度为目标。

## 硬约束

- 只使用 004_05 的 seed 3/4/5 固定 checkpoint、正式 step/episode trace、冻结配置和 004_07_02 已验证的 observed-weather 输入及运行方式。
- 不训练、不更新模型、不改 PPO/reward/约束/动作空间，不重新筛 seed，不改 DSSAT 输入。
- 允许且仅允许固定 checkpoint 的 evaluation-only replay，用于补采原结果缺失的 pre-action observation、mask 和策略分布；不做 counterfactual state intervention。
- 先跑 seed 5 / 2019 单 episode smoke。只有 observation schema 与维度闭合、mask 有效、predict 与策略分布 argmax 一致、动作 trace 与正式 trace 一致、yield/I/N 与正式 endpoint 闭合、RSS 门槛通过，才串行回放剩余 29 个 seed-year。任何门槛失败即停止正式回放，保留失败证据并报告。
- CPU 单进程、每次仅一个模型与一个 DSSAT 环境、环境 cache=1；每 10 步检查进程树 RSS，达到 2048 MiB 立即停止。不得并行运行 30 个 season。
- 不覆盖既有文件；只新建本任务 prompt、脚本、结果目录和报告。不 commit、不 push。
- 使用 observation 生成与 policy 实际输入的真实字段顺序；若不能与 observation_variables/向量维度无歧义对齐，不可臆造字段名，需标记 schema 不完整并停止正式回放。
- 配置注明 observation/VecNormalize normalization 关闭。仍须记录原始 observation 与传给 policy 的张量，并数值核实是否一致；不得把 snapshot 的事后状态冒充 PPO 输入。

## 回放和记录

每个环境 decision step 在调用 step(action) 前记录：

- seed、year、timestep、DAP、正式 trace 对应行；如果正式 trace 本身含决策日期/DOY则一并保存，否则显式标 NA，不从 snapshot 倒推；
- 原始 observation 各维度值、字段名/展开索引、dtype/shape；
- `policy.obs_to_tensor` 后送入 actor 的 policy input；
- 原始 unmasked logits、probabilities；
- 原始 boolean action mask（16 维）、合法动作数；
- masked logits、probabilities；
- deterministic `model.predict` action、masked distribution argmax、两者一致性；
- 选中动作概率、masked top-1/top-2 probability 和 logit margin、未加 mask 的 argmax，以及 raw argmax 是否被 mask 禁止；
- 正式 trace 的 action index、灌溉/N 剂量供逐步核验；随后记录 step reward、终止标志。

用项目原始 observation schema 解析向量，不依赖 DSSAT snapshot 推断 PPO 输入。日志可采用扁平 CSV：每行一个 step，observation `obs__*`、policy input `input__*`、mask `mask__a00..a15`、两种 logits/probabilities `raw_logit__a*` / `raw_prob__a*` / `masked_logit__a*` / `masked_prob__a*`。保留所有 16 个动作维度；无效动作的 masked logits 记录其实际大负值，同时 probs 应为零或数值容差内为零。

## 闭合验证

- 模型文件 SHA256 与 004_05 manifest 匹配；读取并冻结 run config、normalization、action grid、安全 mask/reward 配置哈希。
- Replay 按 seed/year 与 004_05 正式 step trace 对齐；逐步比较 timestep、DAP、action_index、I、N。要求所有年份 action 序列逐步一致；若失败停止，不把新 replay 当正式模型行为证据。
- Episode steps、动作总水、N、final yield 与 004_05/004_07_02 正式记录核对，容差沿用 004_07_02（yield、I、N 均不超过 1 个原单位）。
- 对每步核对 `model.predict(deterministic=True, action_masks=mask)` 与从 masked policy distribution 取 argmax 的动作一致。
- 检查 mask 至少一个合法动作、实际动作合法、16 动作维数与正式 trace 映射一致。
- 保存 runtime/package 版本、模型/config/input SHA256、RSS峰值、逐年回放状态和失败信息。

## 分析

1. 按 seed×year×(DAP, dap_occurrence) 对齐 pre-action observation；同一年同一个 DAP 若出现多个 decision timestep，必须用其在该 DAP 内按 timestep 排序的 occurrence 编号分别配对，不得把同年重复记录混在跨年组。计算每个变量覆盖、min/max/range/std、跨年标准化差异和全维 observation pairwise 距离；重点报告共同关键 DAP-occurrence（尤其 DAP 0、8、15、31、61 的 occurrence 0）。
2. 在同一 seed×(DAP, dap_occurrence) 汇总 16 维 mask、合法动作数、raw/masked policy distributions、raw/masked argmax、chosen probability 和 margin。Mask blocking 只在 legal action count > 1 的决策上计算；top-1/top-2 margin 只允许比较合法动作，少于两个合法动作时记 NA。计算跨年 mask Hamming/Jaccard 差、policy distribution Jensen–Shannon divergence、argmax 切换率。
3. 将每个差异归到 A/B/C/D 证据类别，但允许混合或 insufficient；不得从相同 argmax 单独推断 policy 不响应，也不得从外部 rainfall/soil-water snapshot 推断其是 policy input。
4. seed 3、4、5 使用同一量纲/定义对比，但分别说明每个策略自身闭环 rollout 的状态。描述是观察性策略诊断，不声称因果。
5. seed 5 重点报告：不同年份哪些 observation 维度改变、policy logits/probability 怎么变、mask 是否挡住 raw 候选、chosen action 是否有概率边界变化。区分“网络输出响应”与“最终管理动作响应”。
6. 分开报告逐日 `action_index` 全序列是否一致，以及实际正剂量灌溉/施氮事件序列是否一致；不得把 forced no-op/空施用的动作编码差异误报为农艺管理事件差异。

## 输出

- Prompt：`prompt_02/004_09_yc_observation_mask_action_audit.md`
- 脚本：`src/run_004_09_yc_observation_mask_action_audit.py`
- 结果：`results/yc_random_weather_ppo/004_09_observation_mask_action_audit/`
- 报告：`docs/yc_random_weather_004_09_observation_mask_action_audit.md`

结果至少包含：

- `decision_trace_seed345.csv`
- `episode_reconciliation_seed345.csv`
- `same_dap_observation_summary.csv`
- `same_dap_policy_response.csv`
- `observation_schema.json`
- `analysis_summary.json`
- `input_provenance.json`
- `smoke_manifest.json`、`formal_manifest.json` 及日志
- `figures/observation_separation_seed5.png`
- `figures/policy_probability_by_dap_seed5.png`
- `figures/mask_and_argmax_diagnostics_seed345.png`
- 如已完成 formal replay 后只需修正聚合/报告，不得再次加载 DSSAT 或重放；提供 `--phase analyze`，先将先前派生表、报告和图备份到 `superseded_v1/`，再从 30 个已保存 episode trace 重算，并记录 `analysis_revision_manifest.json`。

绘图沿用 YC 055_03/004_05 正式结果图的简洁轴、字体层级、浅网格、标题与 seed 配色，不另起画风。报告中文，列出数据口径、覆盖率、核验门槛、遗漏与限制。

## 报告结论

对每个 seed 给出 observation separability、policy distribution sensitivity、mask blocking、argmax-boundary evidence 的定量证据。给出以下 seed 5 verdict：

```text
seed5_observation_separability = HIGH / MODERATE / LOW / INSUFFICIENT
seed5_mask_blocking = HIGH / MODERATE / LOW / NONE / INSUFFICIENT
seed5_policy_sensitivity = HIGH / MODERATE / LOW / INSUFFICIENT
seed5_argmax_boundary_evidence = STRONG / MODERATE / WEAK / NONE / INSUFFICIENT
next_step = observation-action issue / PPO optimization / no tuning yet
```

明确回答 A/B/C/D 中哪类证据最强或是否无法区分；提出下一步诊断建议，但不得借本任务调整 observation、mask、reward 或训练。报告最后写明本地 Git 状态；不提交、不推送。
