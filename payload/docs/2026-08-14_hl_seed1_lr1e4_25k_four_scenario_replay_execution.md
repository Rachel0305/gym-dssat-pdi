# HL seed=1 lr=1e-4 25K 四场景回放执行记录

日期：2026-08-14。执行环境为容器 `nifty_taussig`，解释器 `/opt/gym_dssat_pdi/bin/python`，全程单进程；未改动冻结脚本、未训练、未运行 50K/75K/100K，也未加载 `dssat_auto_external_n`。

## 执行链

隔离 prompt、配置和 runner 分别为：

- `prompts/2026-08-14_hl_seed1_lr1e4_25k_four_scenario_replay.md`
- `configs/074_hla_lowIC_lr1e4_seed1_ckpt25k_four_scenario_replay.json`
- `src/run_074_hla_lowIC_lr1e4_seed1_ckpt25k_four_scenario_replay.py`

dry-run 无缺失项。2014 smoke 通过后才运行 2014–2023 十年；smoke 输出已移动为隔离的 `_smoke` 根，完整回放使用独立根。

## provenance 和传输

完整十年 PPO endpoint 与 seed=1 25K saved validation summary 的最大绝对差为 0.4917 kg/ha（阈值 0.5），10/10 年通过。daily 输出 5728 行、字段无空值；PPO 动作均在 16-action grid；逐年 management-event 累计与 Summary.OUT 的灌溉、氮用量差均为 0。十年跨年动作签名数为 7，未出现单一策略签名塌缩。

## 论文主比较结果

主比较使用四个场景：记录农户模板、官方/推广专家、DSSAT 原生 automatic irrigation、PPO。`dssat_auto_external_n` 明确排除。

| 场景 | 平均产量 (kg/ha) | 平均 WP_ET | 平均 PFP_N | 平均灌溉 (mm) | 平均施氮 (kg/ha) |
|---|---:|---:|---:|---:|---:|
| 记录农户模板 | 6850.7 | 1.543 | 20.74 | 20.0 | 330.0 |
| 官方/推广专家 | 6851.9 | 1.524 | 61.19 | 38.0 | 112.0 |
| DSSAT 原生自动灌溉 | 6857.9 | 1.545 | 不适用（无施氮） | 38.6 | 0.0 |
| PPO（seed=1，25K） | 6797.6 | 1.483 | 28.34 | 145.5 | 240.0 |

相对三个主基线逐年比较，PPO 产量胜场为：记录 0/10（并列 1）、专家 0/10（并列 1）、原生自动灌溉 0/10；相对四基线逐年最大值，PPO 产量 0 胜/1 并列，平均差 -60.4 kg/ha。WP_ET 相对记录 1/10、专家 2/10、原生自动灌溉 0/10（1 并列）；PFP_N 相对记录 10/10，但相对专家 0/10，且原生自动灌溉没有 PFP_N 定义。

## 结论

该 seed=1、lr=1e-4、25K checkpoint 的工程 provenance、动作传输和跨年非塌缩均通过；但在不使用外部自动施氮的论文四场景定义下，PPO 平均产量和 WP_ET 均低于基线最优，不能作为 HL 的 PPO 优势或冻结论文结果。它只能作为“策略机制可运行、但性能未优于主基线”的独立 seed 证据。HL 的论文叙述仍应保持场景依赖、不要宣称普遍优越。

结果根：`benchmark_results/074_00_hla_lowIC_lr1e4_seed1_ckpt25000_four_scenario_replay/`。
