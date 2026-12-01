# 171 SYA PPO 后期策略坍缩诊断记录

日期：2026-08-19  
对象：`170_sya_weather_aug_entcoef002_20k`  站点 SYA  6 个 RAIN-only 情景  2005 物理年份  
目的：解释 2K–20K checkpoint 中 PPO 后期趋于固定策略、情景间动作差异消失的原因。

## 技术结论

当前证据不支持“PPO 训练发生了数值爆炸，导致策略崩坏”这一解释。更准确的结论是：PPO 在当前环境中逐渐收敛到一个跨情景的稳健固定日程；该日程的一部分固定性由动作掩码强制产生，另一部分来自观测和奖励设计。

主要原因按证据强度排序如下：

1. **降雨没有作为直接观测进入策略输入。** 当前运行时观测变量包含 `sw`、`swfac`、`ep` 等土壤水分和胁迫结果，但不包含 `rain`。因此降雨扰动只能通过水分状态和胁迫的滞后变化间接传给 PPO；在扰动刚开始时，多个情景的观测几乎相同，策略自然容易先采取相同动作。
2. **动作掩码不读取天气或当前胁迫。** 它主要依据 DAP、累计灌溉/施氮量、最小间隔和 DAP90 前灌溉保留规则决定合法动作。一个非零动作执行后，连续多天通常只剩 no-op 合法，因此“连续不操作”并不等于 PPO 主动学到了连续 no-op。
3. **奖励结构更容易让固定的稳健投入日程成为局部最优。** 产量奖励主要在终点给出，灌溉和施氮成本立即发生；同时还有胁迫缓解奖励和 SWFAC 过程惩罚。对一个只有 140 天、天气差异只影响一部分阶段的任务，先找到一套可以跨情景保产的日程，比学习细粒度的天气条件策略更容易。
4. **PPO 更新是保守的，而不是剧烈的。** TensorBoard 中 `clip_fraction=0`，`approx_kl` 约为 `1.8e-5–5.7e-5`，没有看到大幅策略跳变。整体 `entropy_loss` 绝对值较小，主要因为大量时间步只有 no-op 合法；在真正有多个合法动作的决策状态中，20K 的平均最大动作概率约 0.54，说明不是完全退化成数学意义上的单一概率分布，而是确定性预测下的 argmax 日程变得稳定。

## 1. 已审计的现象

### 1.1 情景采样不是主要问题

20K 训练期间六个情景的 episode 抽样数为：2005/original=23、2006/early_dry=19、2007/mid_dry=20、2008/late_dry=28、2009/early_wet=28、2010/mid_wet=25。没有某个情景长期未被看到的证据。

### 1.2 动作差异随 checkpoint 非单调，15K 与 20K 已经相同

`170_action_change_summary.csv` 显示：

| checkpoint | 情景间动作变化 | PPO 行为特征 |
|---:|---:|---|
| 2K | early_dry、mid_dry 有响应 | 仍较分散 |
| 5K | 0 | 已出现跨情景共同日程 |
| 10K | early_wet、mid_wet 有响应 | 短暂恢复部分差异 |
| 15K | 0 | 六情景动作相同 |
| 20K | 0 | 与 15K 的动作和指标相同 |

20K 六个情景均执行同一组非零动作：先后为 `I45/N120`、`I30/N40`、`I0/N80`，之后多次 `I15/N0`；总灌溉 240 mm、总施氮 240 kg/ha。该结果表明后期不是“没有输出动作”，而是收敛到了同一个固定投入/时序组合。

### 1.3 当前动作差异审计有记录层污染

情景环境实际把所有模拟固定在 2005，并通过情景输入根目录选择不同的 CNSY0501.WTH；但评估函数又用 `weather_for_daily(config)` 按内部情景键 2005–2010 去填 daily CSV 的 `rain/srad/tmax/tmin` 列。

因此，`SYA_2009_seed0_ckpt20000_daily.csv` 中的天气列代表干净的 2009 天气，而不是 `early_wet` 情景实际使用的 2005 年扰动天气。这个问题不会自动证明 DSSAT 没有读取情景 WTH，但会使基于 daily CSV 的“动作—天气对应关系”不可信。修正该映射前，不应把当前 CSV 天气列用于最终响应结论。

## 2. 观测链：降雨扰动进入 DSSAT，但没有直接进入 PPO

### 2.1 运行时观测合同

诊断重放获得的实际观测变量为：

`cumsumfert, dap, dtt, ep, grnwt, istage, nstres, rtdep, srad, sw, swfac, tmax, topwt, totir, vstage, wtdep, xlai`

其中没有 `rain`，也没有 `tmin`。运行时合同保存在：

`benchmark_results/171_sya_ppo_collapse_diagnosis/171_runtime_observation_contract.json`

安装的 gym-DSSAT 配置同时定义了 `rain` 状态变量，但在 `setting.all.state` 列表中没有把它列入实际学习状态。这是“变量被定义”与“变量被送入策略网络”之间的关键区别。

### 2.2 同一固定动作序列下，情景状态确实会分化

为排除 PPO 反馈影响，诊断使用 20K original 的同一动作序列重放六个情景，比较每个时间步的观测向量：

- late_dry、mid_dry 在扰动尚未开始的窗口内与 original 完全相同；
- 扰动发生后，`obs_l2_vs_original` 明显增大；
- early_dry 在 DAP61–90 的平均观测差异约 87.3，mid_dry 约 387.9，late_dry 约 420.3；
- early_wet、mid_wet 也在对应窗口后出现明显差异。

所以当前结论不是“DSSAT 没有读取伪年份/扰动天气”，而是：**天气已经改变了 DSSAT 状态，但 PPO 没有看到最直接、最及时的降雨信号。**

## 3. 动作掩码：固定行为的一部分是被环境强制出来的

当前动作网格为 4×4 共 16 个组合，但合法性主要由以下规则决定：

- 每日灌溉和施氮上限；
- 季节灌溉 240 mm、施氮 250 kg/ha 软上限；
- 两次灌溉/施肥之间至少 7 天；
- 施肥允许到 DAP90；
- DAP90 以前累计灌溉不超过 195 mm，为后期保留 45 mm。

这些规则没有读取 `rain`、`swfac` 或 DSSAT 的即时水分胁迫。诊断日志还显示：20K 时在实际决策状态平均只有约 14 个时间步拥有多个合法动作；执行一个施肥/灌溉动作后，随后的间隔期通常只有 no-op 合法。

因此应把行为拆成两部分：

`PPO 选择少量非零动作的时间和剂量` + `动作掩码强制的间隔期 no-op`。

如果直接用全日 action-change rate 判断 PPO 是否“学会不操作”，会高估策略坍缩。

## 4. 奖励链：为什么固定投入日程容易被保留下来

当前 reward 的关键组成是：

- 终点产量项：`yield_coef × final_grnwt`；
- 每次动作立即扣除水、氮成本；
- 只有水分/氮胁迫改善时才给 stress-relief bonus；
- `reward_scale=0.001`；
- SWFAC 超过 0.05 时增加过程惩罚，系数 50；
- `gamma=1.0`、`gae_lambda=1.0`，单个 episode 为约 140 个时间步。

这会形成一个很强的偏好：找到一套跨情景都不太差的“保守投入日程”后，继续尝试天气依赖的替代动作需要承担即时成本，但收益要等到后续状态甚至终点才体现。若观测又没有直接降雨，PPO 很难把“这次降雨变化导致下一步应改动作”的信用分配稳定学出来。

这可以解释为什么 15K/20K 的总灌溉都回到 240 mm、施氮 240 kg/ha，并且六个情景的 action sequence 完全相同；但它仍然需要一个奖励消融实验才能把“奖励偏好”从“观测不足”中完全分离出来。

## 5. PPO 本身是否发生了不稳定更新

现有 TensorBoard 证据：

| step | entropy_loss | approx_kl | clip_fraction | explained_variance | ep_rew_mean |
|---:|---:|---:|---:|---:|---:|
| 2,016 | -0.1892 | 5.16e-5 | 0 | 0.5444 | 0.8326 |
| 5,040 | -0.1493 | 1.85e-5 | 0 | 0.4107 | 0.8416 |
| 10,080 | -0.1199 | 3.01e-5 | 0 | 0.5484 | 0.8452 |
| 20,016 | -0.1491 | 5.67e-5 | 0 | 0.8850 | 0.8625 |

这更像“小步、保守更新后收敛”，而不是 PPO 更新爆炸。直接读取策略分布后：

- 2K 的有多个合法动作决策状态，平均最大动作概率约 0.36；
- 15K 约 0.45；
- 20K 约 0.54；
- 20K 的这些决策状态在六个天气情景间 action argmax 完全相同，策略概率差异通常小于 0.02，最大约 0.062。

因此“固定策略”主要是确定性推理下的稳定 argmax，加上动作掩码强制 no-op；不能简单表述为“PPO 的熵掉到零导致崩溃”。

## 6. 已证实、较可能和未证实的原因

### 已证实

- 情景采样基本均衡；
- 固定管理下天气扰动能改变 DSSAT 输出；
- 现有运行时策略观测不含 `rain`；
- 动作掩码不按天气/胁迫变化；
- 20K 的动作在六情景间固定，15K 与 20K 相同；
- PPO 的 KL 和 clip 指标没有显示剧烈更新；
- 现有 daily CSV 天气字段与实际情景 WTH 存在映射风险。

### 较可能

- 缺少直接降雨观测导致天气变化的信用分配滞后；
- 稀疏终点产量、即时资源成本和过程惩罚共同偏向鲁棒固定投入日程；
- 最小间隔、累计上限、DAP90 保留规则压缩了真正可学习的决策点。

### 尚未单独因果验证

- 仅添加 `rain` 观测能否恢复情景依赖动作；
- 解除/放宽 mask 后，固定行为减少多少；
- 去掉 SWFAC guardrail 或调整成本后，策略是否仍收敛到同一日程；
- 更换随机种子后，固定日程是否仍出现以及出现在哪个 checkpoint。

## 7. 最小、低算力的验证顺序

不建议现在直接把 20K 加到更长。建议先做以下四个隔离实验，每个先做 2K smoke：

1. **先修正评估记录映射。** daily CSV 的天气列必须来自实际情景 WTH，且保留 `source_year=2005` 与 `weather_variant`，避免把内部情景键当成物理年份。
2. **只加入直接降雨观测。** 不改 reward、action grid、mask 和 PPO 超参数。判据是：在多个合法动作决策状态，情景间 action argmax 或动作概率是否出现可重复差异。
3. **只做 mask 审计/敏感性实验。** 先不改训练，统计每个 DAP 的 pre-action legal-action count；如果需要训练，再只放宽一个规则，不能同时改 reward 和 observation。
4. **最后做 reward credit ablation。** 只改变终点产量/即时成本/guardrail 中的一项，观察固定日程是否仍出现；这一步用于确认奖励是否是主导原因，而不是用来“调参让 PPO 赢”。

只有当第 2 步证明 PPO 能利用直接天气信息、且第 3–4 步能够解释固定行为来源后，才有必要讨论 5K、20K 或更多情景训练。当前证据下，继续延长同一观测、同一 mask、同一 reward 的训练，预计只会把同一固定策略学得更稳定，不能解决根因。

## 证据文件

- [20K 结果](../benchmark_results/170_sya_weather_aug_entcoef002_20k/170_result.json)
- [情景动作变化表](../benchmark_results/170_sya_weather_aug_entcoef002_20k/evaluation/170_action_change_summary.csv)
- [20K 策略逐步审计](../benchmark_results/171_sya_ppo_collapse_diagnosis/171_policy_step_audit.csv)
- [checkpoint 策略摘要](../benchmark_results/171_sya_ppo_collapse_diagnosis/171_policy_checkpoint_summary.csv)
- [固定动作序列下的观测差异](../benchmark_results/171_sya_ppo_collapse_diagnosis/171_replay_observation_summary.csv)
- [运行时观测合同](../benchmark_results/171_sya_ppo_collapse_diagnosis/171_runtime_observation_contract.json)
- [训练情景抽样计数](../benchmark_results/170_sya_weather_aug_entcoef002_20k/logs/032_22_training_year_reset_counts.csv)
- [天气列填充逻辑](../src/run_lc_multiyear_free_timing_ppo_smoke_032_10.py)
- [动作掩码与奖励逻辑](../src/run_free_timing_stress_aware_ppo_dqn_smoke_032_00.py)
