# 099_00 FQ ncost=2.5 independent seed=1 2K smoke

在 `nifty_taussig` 容器中使用 `/opt/gym_dssat_pdi/bin/python`，对 FQA/FQ originIC 运行一次独立 seed=1 的 2K MaskablePPO smoke，用于检验 097/098 中早期 checkpoint 行为是否跨 seed 可复现。

## 固定条件

- 唯一变化是 `seed=1`；reward、PPO、raw observation、动作格、安全层、训练/验证年份全部沿用 seed=0 分支。
- `nitrogen_cost=2.5`；lr=3e-4、gamma=1、gae=1、n_steps=batch=144、n_epochs=5、ent_coef=.01、net=[64,64]。
- 训练 2,000 steps，保存 1K/2K；无天气预报、无 external-N、无 `dssat_auto_external_n`。

## 严格 smoke gate

- 10 年 daily/字段完整；动作格、raw→safe→DSSAT 传输无 mismatch；DAP1 后有动作；至少 3 个非零动作组合。
- 跨年 action signature>1，少数 signature 至少覆盖 2 年；排除已知原始 2018 输入异常后仍至少有 2 个 signature。
- WP_ET 不从 2K training summary 推断。

## 边界

- 本任务只做 seed=1 2K smoke；不做 5K/10K、五情景 replay、25K/50K/75K/100K。
- gate 失败立即停止；gate 通过也只记录为进入下一阶段的资格，不自动长训或冻结。
