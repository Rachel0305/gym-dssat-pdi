# 040_24 SYA lowIC PPO 分阶段灌溉保水约束任务书

## 这一步要解决的问题

040_23 补全 WP_ET 后确认：040_20/040_13 rework 的 PPO 不是成功策略。它在 SYA 2014–2023 每年输出几乎相同的动作序列，把 150 mm 灌溉水基本集中在 DAP1–38，导致 2014、2015、2017、2020 等 lowIC 年份中后期水分胁迫压不住，平均产量比 official expert 低约 2279 kg/ha，WP_ET 也更低。

因此本任务不是继续解释旧结果，而是专门修正“过早灌水、后期无水可用”的动作约束漏洞。

## 唯一核心改动

保留自由时序：agent 每天仍然可以观察、每天仍然可以选择动作。

但新增分阶段灌溉预算 mask：

```text
if DAP <= 30:
    cumulative_irrigation_after_action <= 60 mm

if DAP <= 60:
    cumulative_irrigation_after_action <= 105 mm

season_irrigation_soft_limit remains 160 mm
```

含义：

- 前 30 天不能把水用到 90 或 150 mm；
- 前 60 天最多用 105 mm；
- 至少保留约 55 mm 给 DAP60 以后；
- 仍然不是 expert-DAP 固定窗口，PPO 仍在日尺度自由决策。

## 保持不变

- 输入源仍为：`DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/`
- 站点仍为：SYA
- 年份划分仍为：训练 2005–2013，验证 2014–2023
- 算法仍为：MaskablePPO
- 训练步数默认：100000
- checkpoint：25000、50000、75000、100000
- 灌溉档位仍为：0/15/30/45 mm
- 施氮档位仍为：0/40/80/120 kg/ha
- 最小灌溉/施肥间隔、单季水氮上限、DAP90 后禁氮均沿用原配置
- reward 不改，仍沿用 040_00/040_13 的 stress-aware reward

## 执行顺序

1. dry-run 检查：

```bash
python run_sya_lowIC_ppo_staged_irrigation_reserve_mask_040_24.py --dry-run
```

2. 2K smoke：

```bash
python run_sya_lowIC_ppo_staged_irrigation_reserve_mask_040_24.py --timesteps 2000 --checkpoint-steps 1000,2000 --suffix smoke2k
```

3. 若 smoke 能正常完成且没有输入源错误，再跑 100K：

```bash
python run_sya_lowIC_ppo_staged_irrigation_reserve_mask_040_24.py
```

## 预期观察指标

- DAP1–30 灌溉是否被限制到 ≤60 mm；
- DAP1–60 灌溉是否被限制到 ≤105 mm；
- DAP60 后是否保留并使用水；
- 2014、2015、2017、2020 的水分胁迫是否下降；
- 产量和 WP_ET 是否相对 040_20 明显恢复。

## 成功/失败解释

- 如果产量明显恢复且水分胁迫下降，说明旧 PPO 的主要问题确实是早期过度用水。
- 如果约束生效但产量仍低，说明问题不只是早灌，可能还需要改 reward 或加入天气/土壤水状态的更强响应信号。
- 本任务不允许看到结果后现场调整 60/105 阈值；若要调整，必须另开新任务重新预注册。

