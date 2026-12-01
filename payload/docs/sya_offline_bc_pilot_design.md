# SY 单站点低算力离线轨迹与 BC pilot 设计

本 pilot 只固定 SYA/SY、`originIC`、品种 FY0985、土壤 SY99001200 和项目中已经存在的 2012/2014/2015 天气输入。它不训练 PPO，不改变 reward、动作空间、action mask 或现有 PPO 主流程，也不实现 Offline RL。

## 数据契约

- 运行契约沿用现有 046_10 的实际 wrapper：I=`[0,15,30,45]` mm，N=`[0,40,80,120]` kg/ha，16 个联合动作；实际 040_36 late-irrigation reserve 和 SWFAC guardrail 会原样记录。
- `state_t` 和 `next_state_t` 是运行时 PPO observation 的完整展平向量；天气预报关闭。当前已核对为 25 维，包括 9 层 `sw` 展开项，且 `nstres` 在已验证的 PPO observation 中。
- 每条 transition 还保存 pre-action `legal_action_mask_t`、动作索引和物理剂量、reward、done、站点、年份、天气、品种、策略来源和 projection 标记。

## 行为策略

主数据集包含现有静态 recorded template、项目已有 extension expert 输出的合法动作网格投影、只使用最终 PPO 可观测状态的水氮/阶段规则、以及当前合法动作网格上的确定性 round-robin、target-grid 和 stage-sweep 结构化探索。投影后的动作不会冒充原始农户或专家动作；没有年度真实农户记录时，报告会明确保留 `static_template_not_annual_real_farmer_record`。

现有 PPO checkpoint 只作为可选的 `ppo_contrast`，默认不混入 BC 训练集，也不称为 expert。

## BC 与验收门

BC 使用 CPU-only、标准化 1-NN 联合动作分类器，先在离线行为数据上检查合法率、动作复现率和动作多样性，再将一条 BC 策略放回同一 DSSAT 输入契约跑完整生育期。`WP_ET` 只从本次运行保存的 `Summary.OUT` 的有效 `ETCP` 计算；缺失或无效时保持 unavailable，绝不从日尺度 CSV 推算。

低算力顺序：

```text
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python /workspace/src/sya_offline_bc_pilot.py --audit-only
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python /workspace/src/sya_offline_bc_pilot.py --smoke
```

smoke 默认只使用 SY2014，最多运行四条行为轨迹和一条 BC DSSAT replay；只有 smoke 的数据质量和完整生育期门通过后，才建议另行确认是否扩展到配置中的三个 SY 年份。

## 100 条轨迹扩展门槛

`--coverage100` 只生成 100 条 SY 行为轨迹并做质量、动作覆盖和 BC 验证，不启动 Offline RL。数据质量门要求行为轨迹 DSSAT 完成率至少 95%、transition 字段完整、state/next_state 为 25 维、mask 为 16 维、执行动作 100% 合法、状态和 reward 有限、完成轨迹产量非负，且失败任务保留错误原因。覆盖门在真正的决策日统计：16 个联合动作全部出现，每个非零动作至少出现 4 次，正向动作率至少 10%，并且至少有 4 类行为策略。

BC 不以总体 accuracy 单独验收，同时输出 always-no-op 基线、macro-F1、各动作 recall、正向动作 recall、合法率和决策日预测动作数；还将 BC 放回同一 DSSAT 输入契约检查完整生育期、产量、灌溉量、施氮量、WP_ET 和 PFP_N。BC 只使用 state_t 与 legal_action_mask_t，不读取 DSSAT 未暴露变量；WP_ET 缺少有效 Summary.OUT/ETCP 时报告 unavailable。数据质量、覆盖和 BC 三个门分别记录，全部通过前不进入更大规模数据生成，也不进入 Offline RL。

运行命令：

```text
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python /workspace/src/sya_offline_bc_pilot.py --coverage100
```

输出目录默认为 `benchmark_results/sya_offline_bc_pilot_coverage100_v1`，非空目录会拒绝写入，不覆盖已有 PPO、checkpoint、reward 或结果文件。
