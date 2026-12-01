# 095_00 FQ low-N reward single-factor 2K smoke

在 `nifty_taussig` 容器内使用 `/opt/gym_dssat_pdi/bin/python`，对 FQA/FQ originIC 运行一次隔离的 2K MaskablePPO smoke。

## 唯一 reward 干预

仅将 `reward.nitrogen_cost` 从当前 1.58 提高到 2.5，并更新 reward 标识为 `fqa_low_n_project_cost_single_factor`。保持 `yield_coef=0.158`、`water_cost=1.1`、水/氮 stress-relief 系数、reward_scale、PPO 参数、seed=0、raw observation、16 动作格、I240 分阶段/后期保留安全层、输入年份和 native DSSAT 管理全部不变。

选择 2.5 是依据 091 固定动作格中 N80/N120 候选的低氮信号；不直接采用旧 FQA2014 ncost=3 结果，避免把旧单站点 reward 试验当作当前 051 PPO 的同口径证据。

禁止修改原始输入、使用 `dssat_auto_external_n` 或运行 25K/50K/75K/100K。

## 严格 2K 闸门

- 10 个验证年 daily 完整，动作格和请求→安全→DSSAT 传输无 mismatch；
- DAP1 后仍有正动作，至少 3 个非零动作对；
- 排除已知原始 2018 输入异常后，其余 9 个年份至少出现两个完整动作签名；
- WP_ET 未由 2K evaluator 导出时不得推断。

若闸门失败，立即停止该 reward 分支，不进入长训练。
