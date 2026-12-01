# 042_08 SYA lowIC BC warm-start 多样性保留审计

## 背景

042_07 证明：041_02 teacher 本身不是模板化的，10 个验证年份有 9 套不同非零动作签名；但 042_02 的 PPO checkpoint 0（BC init）已经变成唯一动作签名。

因此模板化不是 PPO 75K 后期才产生，而是在 BC warm-start 后就已经出现。

## 目标

本任务只比较不同 BC warm-start 方式在“初始化策略”阶段能否保留 teacher 的跨年动作差异。

不做 PPO finetune，不做参数扫描，不把结果当作最终策略。

## 固定不变的内容

- 输入：`DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual`
- 环境：SYA lowIC
- 年份：2014--2023 验证年份
- 观测：沿用 042_02 的归一化基础观测 + 天气/短期预报特征
- 动作空间与安全约束：沿用 040/042 主线
- reward：沿用 042_02
- teacher 数据：沿用 041_02，不新增 DSSAT teacher 搜索

## 本任务比较的 BC 变体

1. `baseline_balanced_20ep_f50`
   - 复刻 041_04 balanced BC：20 epoch，每个 batch 约 50% 非零动作。
   - 作用：确认现有 BC 初始化是否复现模板化。

2. `weak_balanced_5ep_f30`
   - 5 epoch，每个 batch 约 30% 非零动作。
   - 作用：降低非零动作过强锚定，看是否保留更多跨年差异。

3. `natural_weighted_20ep`
   - 使用原始 BC 数据分布和样本权重，不强行把非零动作拉到 50%。
   - 作用：检查模板化是否由强制非零均衡采样造成。

## 预注册判据

每个 BC 变体只看 checkpoint 0，即 BC init 后的确定性策略。

通过多样性审计的最低标准：

- `unique_nonzero_action_signatures >= 3`
- `sd_total_irrigation > 0`
- `sd_total_nitrogen > 0`
- `mean_irrigation_event_dap_sd > 0`

若没有任何 BC 变体通过，则停止，不进入 PPO finetune；说明仅修改 BC 强度不足以恢复响应性。

若至少一个 BC 变体通过，则下一步才允许把该 BC 变体作为候选初始化进入 PPO smoke，并继续使用 042_05/042_06 的 endpoint + response guardrail。

## 纪律

- 本任务不允许根据结果现场新增 BC 变体。
- 本任务不允许挑选“指标最好但仍模板化”的 BC 初始化。
- 本任务只回答“BC 初始化能不能保留 teacher 多样性”，不宣称训练成功。
