# HLA 十年×六天气情景增强 PPO：100K 完整探索记录

日期：2026-08-24  
站点：HLA（HL）  
训练目标：在复用原 HLA 训练、验证、动作空间、观测和奖励函数的前提下，仅扩展训练天气，判断增强数据能否减轻 PPO 策略固定、策略坍缩和指标崩溃，并从中间指标定位后续站点专属修改方向。

## 1. 结论先说

1. 已完成修复后的 **10 年×6 天气情景、100K PPO**。训练覆盖 60/60 个情景、10/10 个源年份和 6/6 个天气变体，峰值内存约 1122.6 MB，没有 OOM。
2. 修复后的增强数据可以训练出“可用且非固定”的 HLA PPO：
   - 10K：10/10 个验证年产生不同动作序列，yield=6822.3 kg/ha，精确 `WP_ET`=1.502 kg/m³；
   - 100K：6/10 个动作序列，yield=6840.5 kg/ha，精确 `WP_ET`=1.489 kg/m³；
   - 75K 的单一动作序列和指标坍缩在 100K 得到恢复，说明按用户要求训练到 100K 是必要的。
3. 100K 的恢复不是资源效率前沿的全面改善：它回到 I=240 mm、N=240 kg/ha 的高投入策略，`PFP_N`=28.50 kg/kg。
4. 当前行为优先候选是 **10K**：动作多样性最好、`WP_ET` 最高、灌溉量略低于 100K，且产量只比 100K 低约 0.27%。
5. 不能声称数据增强已经超过旧 HLA 最优前沿。旧未增强 25K 的 yield=6844.4、`WP_ET`=1.514、`PFP_N`=28.52、I=225 mm、N=240 kg/ha，仍略优于新 10K。
6. 第一版增强 100K 不是有效的增强效果实验：生成器把 DSSAT `.WTH` 天气字段写成宽度 7，而原始固定格式要求宽度 6，导致 DSSAT 错读天气。该结果保留为“工程失败—定位—修复”的诊断案例，不进入有效模型比较。

## 2. 统一对比合同

| 项目 | 旧未增强 HLA | 修复后的增强 HLA |
|---|---|---|
| 训练源年份 | 2004–2013，共 10 年 | 2004–2013，每年扩展为 6 个情景，共 60 个训练情景 |
| 验证年份 | 2014–2023，共 10 年 | 完全相同，且文件哈希审计无变化 |
| 初始条件 | 同一 HLA lowIC 输入 | 同一 HLA lowIC 输入 |
| PPO | MaskablePPO，seed=0 | 相同 |
| 动作网格 | I={0,15,30,45} mm；N={0,40,80,120} kg/ha | 相同 16 动作 |
| 观测 | 原始观测，不增加天气编码 | 相同 |
| 奖励/安全约束 | 原 HLA 框架 | 完全复用，不在本轮修改 |
| 训练步数 | 可用 checkpoint：25K/50K/75K/100K | 10K/25K/50K/75K/100K，实际 PPO 步数 100080 |
| 唯一实验变量 | 无天气增强 | 训练天气情景增强 |

旧对照根目录：`benchmark_results/054_00_hla_lowIC_expanded_action_maskableppo`。  
增强数据输入根目录：`DSSAT_auto_validation/hla_lowIC_weather_scenario_bank_208_v2_fixed_width`。  
有效 100K 输出根目录：`benchmark_results/210HLA_hla_lowIC_10y_six_weather_fixed_width_balanced_maskableppo`。

## 3. 数据增强如何完成

### 3.1 六个天气情景

每个源年份保留 1 个原始情景，并只对降雨做分阶段扰动，形成 6 个情景：

| 情景 | 扰动规则 |
|---|---|
| original | 原始天气，不改变 |
| early_dry | 生育前期降雨×0.5 |
| mid_dry | 生育中期降雨×0.5 |
| late_dry | 生育后期降雨×0.5 |
| early_wet | 生育前期降雨×1.5 |
| mid_wet | 生育中期降雨×1.5 |

10 个源年份×6 个情景=60 个训练情景。增强情景映射到 1950–1999 的唯一伪年份，原始训练年份保留 2004–2013，验证年份保留 2014–2023，避免年份 ID 冲突。

### 3.2 v1 失败与根因

- v1 生成器把 `DATE` 后四个天气字段写为每列宽 7，数据行长度为 35；原 DSSAT 文件和 v2 均为每列宽 6、数据行长度 31。
- v1 增强伪年份在 DSSAT 日志中出现异常低降雨、开花延迟和不成熟，五个增强变体平均 episode reward 全部为负。
- 207HLA 把完全相同的原始气象克隆到其他年份仍能正常成熟，排除了“伪年份本身造成失败”。
- 因而根因是固定宽度格式，而不是年份边界、PPO 或奖励函数。

### 3.3 v2 修复与四重门槛

1. **文件级审计（208HLA）**：60 个训练情景、10 个验证年、静态输入一致、验证哈希不变、天气数据行宽度 31。
2. **DSSAT 物理门槛（209HLA）**：抽查同一源年六变体，全部完成模拟、全部成熟、全部为正产量；`.WTH` 降雨与 DSSAT 日志降雨误差≤2 mm；检测到真实物理响应。
3. **2K 训练门槛（210HLA smoke）**：平衡情景采样覆盖 10/10 源年和 6/6 变体；最终验证动作序列为 9 种；峰值内存约 392.7 MB。
4. **100K 正式门槛（210HLA formal）**：60/60 情景全部覆盖，每个情景被启动 11–12 次，共 686 个 episode starts；训练过程保存全部 CSV、JSONL、checkpoint 和验证输出。

## 4. 代码、配置、记录和结果在哪里

| 任务 | 作用 | 主要代码/配置 | 记录/结果 |
|---|---|---|---|
| 202HLA | v1 十年×六天气生成 | `src/build_202HLA_hla_lowIC_weather_scenario_bank.py`；`configs/202HLA_*.json` | `docs/202HLA_*_record.md`；`benchmark_results/202HLA_*` |
| 203/204HLA | v1 smoke、平衡采样和无效 100K | `src/run_203HLA_*.py`；`src/run_204HLA_*.py` | `docs/205HLA_hla_weather_aug_100k_diagnostics_record.md` |
| 206HLA | 复现 v1 DSSAT 物理异常 | `src/audit_206HLA_*.py` | `benchmark_results/206HLA_*` |
| 207HLA | 排除伪年份边界原因 | `src/audit_207HLA_hla_lowIC_year_boundary_parity_probe.py` | `docs/207HLA_hla_lowIC_year_boundary_parity_probe_record.md` |
| 208HLA | 固定宽度 v2 数据生成 | `src/build_208HLA_hla_lowIC_weather_scenario_bank_v2_fixed_width.py`；`configs/208HLA_*.json` | `docs/208HLA_hla_lowIC_weather_scenario_bank_v2_fixed_width_record.md` |
| 209HLA | 训练前 DSSAT 物理门槛 | `src/audit_209HLA_hla_lowIC_v2_weather_physical_gate.py`；`src/finalize_209HLA_*.py` | `docs/209HLA_hla_lowIC_v2_weather_physical_gate_record.md` |
| 210HLA | v2 2K smoke 与 100K 正式训练 | `src/run_210HLA_hla_lowIC_10y_six_weather_fixed_width_balanced_maskableppo.py`；`configs/210HLA_*.json` | `docs/210HLA_hla_lowIC_10y_six_weather_fixed_width_balanced_maskableppo_record.md`；`benchmark_results/210HLA_*` |
| 211HLA | 五个 checkpoint 精确 `WP_ET` 回放 | `src/run_211HLA_hla_v2_exact_wp_et_replays.py` | `benchmark_results/211HLA_hla_v2_exact_wp_et_replays` |
| 212HLA | 旧/v1/v2 与训练阶段综合诊断 | `src/analyze_212HLA_hla_fixed_width_100k_diagnostics.py` | `docs/212HLA_hla_fixed_width_100k_diagnostics_record.md`；`benchmark_results/212HLA_*` |

209HLA 首次完成六次 DSSAT 回放后，因 `numpy.bool_` 无法直接写入 JSON 而在汇总阶段失败。原脚本已备份到 `backups/2026-08-24_209HLA_physical_gate_before_bool_serialization_fix.py`，随后仅修复布尔类型序列化，并用 finalize 脚本复用已有回放输出，没有浪费算力重复跑 DSSAT。该失败、修复和复用过程均保留在记录中。

## 5. 100K checkpoint 结果

`WP_ET` 均来自 211HLA 对 DSSAT `Summary.OUT/ETCP` 的精确回放，不用缺失 ET 时的近似值。

| checkpoint | yield (kg/ha) | WP_ET (kg/m³) | PFP_N (kg/kg) | I (mm) | N (kg/ha) | 验证动作序列数 | 验证 no-op 比例 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10K | 6822.3 | **1.502** | 28.43 | 228 | 240 | **10** | 0.933 |
| 25K | 6833.6 | 1.445 | 28.47 | 240 | 240 | 1 | 0.888 |
| 50K | 6482.7 | 1.460 | 33.24 | 102 | 196 | 2 | 0.980 |
| 75K | 5586.3 | 1.346 | **46.55** | 45 | 120 | 1 | 0.993 |
| 100K | **6840.5** | 1.489 | 28.50 | 240 | 240 | 6 | 0.874 |

指标最优 checkpoint 不一致：yield 最优为 100K，`WP_ET` 最优为 10K，`PFP_N` 最优为 75K；但 75K 的低产量和单一动作序列使其不能作为可用模型。

## 6. 与旧未增强 HLA 的共同 checkpoint 比较

| checkpoint | Δyield 新−旧 (kg/ha) | ΔWP_ET | ΔPFP_N | 新/旧动作序列数 | 解释 |
|---:|---:|---:|---:|---:|---|
| 25K | −10.8 | −0.069 | −0.04 | 1/10 | 新策略已固定在高投入动作 |
| 50K | −121.1 | +0.035 | +5.72 | 2/2 | 资源效率改善但产量下降 |
| 75K | −745.6 | −0.071 | +20.17 | 1/4 | 低投入策略坍缩，不能接受 |
| 100K | +596.0 | +0.042 | −22.21 | 6/2 | 从 75K 恢复，但回到高 I/N |

没有任何共同 checkpoint 同时改善 yield、`WP_ET` 和 `PFP_N`。因此，增强数据的已证实价值是“增加了有效训练覆盖，并允许 100K 从中途坍缩恢复”，而不是“已经找到全面更优的最终策略”。

## 7. 训练中间过程指标

| 阶段 | 更新数 | median explained variance | EV<0 比例 | p95 value loss | mean KL | 训练请求 no-op 比例 | 峰值 RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0–10K | 69 | 0.459 | 21.7% | 1.039 | 0.000024 | 0.918 | 451.6 |
| 10–25K | 104 | 0.533 | 18.3% | 1.416 | 0.000033 | 0.916 | 563.2 |
| 25–50K | 174 | 0.631 | 24.1% | 2.109 | 0.000041 | 0.916 | 749.6 |
| 50–75K | 173 | 0.665 | 19.7% | 1.187 | 0.000164 | 0.919 | 935.5 |
| 75–100K | 175 | 0.753 | 18.3% | 1.921 | 0.000122 | 0.918 | 1122.6 |

过程判断：

- KL 始终很小，训练请求动作熵和 no-op 比例也没有在 75K 同步崩溃；因此不是典型的 PPO 更新发散或训练环境全局探索突然消失。
- critic 偶发负 explained variance 和 value-loss 尖峰，约 74.2K 曾出现 explained variance≈−6.84，但之后恢复；它们是风险信号，不能单独证明是坍缩根因。
- 真正直接的异常出现在“确定性验证策略”：25K 和 75K 只剩 1 种跨年动作序列。这说明只看训练 reward、KL 或最终 step 会漏掉站点级策略饱和。
- 100K 的恢复证明训练轨迹具有非单调性，不能用单个最终 checkpoint 代表 HLA PPO，也不能看到 75K 失败就提前断言增加步数无效。

## 8. 如何用中间指标修改 HLA 专属框架

本轮先不改 reward，是为了保持“只改变训练天气”的因果对比。下一轮应把有效 v2 数据冻结，再单独改变 HLA 训练/奖励；建议按下列顺序进行：

1. **把 checkpoint 选择从 final-step 改为行为—性能双门槛**：每 5K 对 10 个验证年评估 yield、`WP_ET`、`PFP_N`、I、N、动作序列数和 no-op；动作序列数<3、yield 大幅下降或资源指标同时恶化时，标记坍缩并保留最近一个合格 checkpoint。
2. **将 10K 作为 HLA 行为优先锚点**：后续候选必须与 10K 和旧 25K 同表比较，不能只与旧 100K 比较，也不能只按产量挑 checkpoint。
3. **HLA 专属奖励小规模消融**：固定 16 动作、观测和 v2 天气，只分别测试“灌溉成本增强”“氮肥成本增强”“I+N 成本增强”三个单因素版本；每个版本先 2K 门槛，通过后只跑到 10K。
4. **奖励回拉门槛**：相对当前 10K，要求 yield 不下降超过预注册容忍度（建议 1%），同时 I 或 N 至少一项下降、`WP_ET`/`PFP_N` 不双降、动作序列数≥3；达标版本才扩展至 25K/50K/100K。
5. **如果 reward 消融仍在验证端饱和**：再独立测试 HLA 动作网格或熵/学习率设置，不能与 reward 同时改，避免无法归因。

这套框架符合“每个站点分别通过 PPO”的导师要求：SY 的训练方案可作为来源，但 HLA 的 checkpoint 门槛、资源成本权重和停止/回滚规则由 HLA 自己的中间指标决定。

## 9. 复现命令

以下命令均在项目容器内运行；正式 100K 前已通过 208/209/2K 三道门槛。

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/build_208HLA_hla_lowIC_weather_scenario_bank_v2_fixed_width.py
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/audit_209HLA_hla_lowIC_v2_weather_physical_gate.py
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_210HLA_hla_lowIC_10y_six_weather_fixed_width_balanced_maskableppo.py --smoke
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_210HLA_hla_lowIC_10y_six_weather_fixed_width_balanced_maskableppo.py
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_211HLA_hla_v2_exact_wp_et_replays.py
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/analyze_212HLA_hla_fixed_width_100k_diagnostics.py
```

正式训练耗时约 2163.2 s（约 36.1 min），峰值 RSS 1122.6 MB。完整机器可读结果为 `benchmark_results/210HLA_hla_lowIC_10y_six_weather_fixed_width_balanced_maskableppo/210HLA_formal_result.json` 和 `benchmark_results/212HLA_hla_fixed_width_100k_diagnostics/212HLA_result.json`。

## 10. 汇报时建议使用的表述

> 我们先复用了原 HLA 与 SY 相同的 PPO 框架，把 10 年训练天气扩展为 60 个情景，并把原验证集完全冻结。第一版增强暴露出 DSSAT 固定宽度天气格式错误，我们用独立物理回放定位并修复后，重新完成了 2K 门槛和 100K 正式训练。有效结果显示：HLA 可以训练出非固定策略，且 100K 能从 75K 的坍缩中恢复；但最优产量、用水效率、氮效率和动作多样性落在不同 checkpoint，增强模型尚未全面超过旧 25K 前沿。因此下一步不是直接宣称增强成功，而是冻结有效天气数据，以 10K 行为候选和旧 25K 前沿为双基线，开展 HLA 专属资源成本奖励消融和 5K checkpoint 回拉。

