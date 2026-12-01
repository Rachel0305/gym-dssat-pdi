# HL seed=1 lr=1e-4 25K 四场景独立回放

## 目的

验证 `073_00_hla_lowIC_lr1e4_seed1_rescue25k` 的 25K PPO checkpoint 是否具有可复现的低IC HL 结果，并生成论文主比较所需的四场景结果。

## 固定条件

- 容器：`nifty_taussig`；解释器：`/opt/gym_dssat_pdi/bin/python`；单进程。
- 站点：HLA/HL；输入：`CNHL0701_corrected_IC123.MZX`；lowIC；seed=1。
- checkpoint：25,000；模型和训练摘要只读自 `073_00_hla_lowIC_lr1e4_seed1_rescue25k`。
- 原始 16 动作格：灌溉 `[0,15,30,45]` mm × 氮 `[0,40,80,120]` kg/ha；raw、无天气预报、无归一化。
- PPO 有效参数：lr=1e-4、gamma=1、gae_lambda=1、n_steps=batch=144、n_epochs=5、ent_coef=0.01、net=[64,64]。
- 年份：2014–2023；先只做 2014 smoke，再做完整十年。
- 主比较仅含：记录农户模板、官方/推广专家、DSSAT 原生 automatic irrigation、PPO。
- 禁止使用或解释 `dssat_auto_external_n`；不训练、不改冻结脚本、不跑 50K/75K/100K。

## 闸门

1. dry-run：模型、25K saved endpoint、四类 baseline snapshot、lowIC MZX 和输出根均存在，且输出根为空。
2. 2014 smoke：PPO endpoint 与 073 saved `final_grnwt` 差值 ≤0.5 kg/ha；daily/字段完整；动作在 16-grid；request→safe、raw→safe、safe→DSSAT 传输差为 0。
3. 只有 smoke 通过才运行 2014–2023。任何 endpoint/provenance mismatch 都停止，不放宽容差、不把结果写成性能结论。

## 交付

隔离输出 `benchmark_results/074_00_hla_lowIC_lr1e4_seed1_ckpt25000_four_scenario_replay`，包括 prompt/config 副本、endpoint audit、四场景 season metrics、daily CSV、result JSON 和执行记录。报告 PPO 对四个主场景的 yield、WP_ET、PFP_N、灌溉和氮用量，以及按年胜负数。
