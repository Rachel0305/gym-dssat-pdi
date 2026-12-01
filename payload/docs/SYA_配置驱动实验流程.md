# SYA 配置驱动实验流程

以后每一轮 PPO 参数试验只新建或复制一份 JSON 配置。不要复制训练、基线或绘图代码。

## 唯一需要编辑的内容

配置文件位于 `configs/`，应包含：

- `task_id`、`task_name`：本轮唯一输出目录；
- `input_profile`：`originIC` 或 `lowIC`；
- `training.total_timesteps` 与 `training.checkpoint_steps`；
- `actions.irrigation_levels_mm`、`actions.nitrogen_levels_kg_ha`；
- 训练年、验证年；
- 如需要，`external_auto_n_rule`。

## 固定运行顺序

```bash
# 1. PPO：选择与本轮算法类型对应的 runner，例如标准 PPO 或 046_07 的归一化 PPO
python <ppo_runner>.py --config ../configs/<experiment>.json

# 2. 四基线（相同输入 profile）
python run_sya_baselines_configured_046_03.py --config ../configs/<experiment>.json

# 3. DSSAT auto 灌溉 + 外部 NSTRES 施氮
python run_sya_external_auto_n_rule_046_04.py --config ../configs/<experiment>.json

# 4. 五情景指标/管理柱状图
python build_sya_configured_reporting_046_05.py --config ../configs/<experiment>.json --checkpoint <step>

# 5. 五情景逐日过程图和合并日值
python build_sya_configured_five_scenario_daily_plots_046_06.py --config ../configs/<experiment>.json --checkpoint <step>
```

## 重要边界

- 基线、auto、PPO 必须使用同一个 `input_profile`；
- 046_05/046_06 从 JSON 推导 PPO 输出目录，并按列与 checkpoint 自动识别验证表，不再固定读取 046_02 文件名；
- 若要比较两个 PPO 参数方案，分别保留两份 JSON 和两个输出目录，不覆盖旧结果；
- 训练前先运行该 runner 的 `--dry-run` 或 `--smoke`。
