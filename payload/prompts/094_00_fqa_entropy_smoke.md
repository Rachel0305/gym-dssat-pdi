# 094_00 FQ entropy regularization single-factor 2K smoke

在 `nifty_taussig` 容器内使用 `/opt/gym_dssat_pdi/bin/python`，对 FQA/FQ originIC 做一次隔离的 2K MaskablePPO smoke。

## 唯一干预

仅将 `ent_coef` 从 0.01 提高到 0.02，测试能否减缓训练后期动作塌缩。保持 FQ 051/046_10 的 seed=0、raw observation、无天气预报、I[0,15,30,45]×N[0,40,80,120] 动作格、reward、I240 分阶段/后期保留安全层、学习率、rollout、batch、epoch、网络结构和输入年份不变。不得修改原始输入，不得使用 `dssat_auto_external_n`。

## 2K 闸门

- 1K/2K checkpoint 生成，10 个验证年 daily 完整；
- 请求→安全动作和安全动作→DSSAT 累计传输 mismatch=0；
- 动作仍在声明网格，DAP1 后存在正动作，至少 3 个非零动作对；
- 10 个验证年不能全部使用同一个完整动作签名；必须至少有两个年份采用不同签名，才允许后续考虑 25K；
- 2018 的 0 产量只按已确认的原始输入异常记录，不归因于该 entropy 变体；正式比较必须使用 088 修正天气回放。

若闸门失败，立即停止，不跑 25K/50K/100K；WP_ET 未由 2K evaluator 导出时不得推断。
