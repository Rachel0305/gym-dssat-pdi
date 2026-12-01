# 004_03_01：纠正 YC random-weather PPO pilot 的 reward/config 冲突

继续执行 `004_03_yc_random_weather_ppo_controlled_pilot.md`，但先应用以下优先级更高的纠正说明。

## 1. Canonical 配置优先

本轮目标是检验：

> 在其他训练设置保持不变时，仅改变训练天气来源（historical weather vs WGEN random weather），是否改善 YC PPO 的表现与稳健性。

因此必须沿用仓库当前正式 YC PPO canonical 配置：

```text
benchmark_results/055_00_yca_lowIC_expanded_action_maskableppo/configs/config_032_00_free_timing_stress_aware_ppo_dqn_smoke.yaml
```

以该正式配置实际定义的：

```text
reward
PPO hyperparameters
policy/network
action space
observation space
management constraints
normalization
training budget
```

为本轮两组实验的共同冻结基线。

## 2. 原 prompt 中旧 reward 公式作废

`004_03_yc_random_weather_ppo_controlled_pilot.md` 中写死的：

```text
0.06 * final_grnwt - 0.04 * cumfert
```

属于旧配置口径，在本轮任务中标记为：

```text
SUPERSEDED / NOT_APPLICABLE
```

不要据此建立新的 pilot baseline。

不要修改 `055_00` canonical reward 去迁就旧公式。

## 3. 实验唯一主要自变量

保持：

```text
Training regime A = HISTORICAL_WEATHER
Training regime B = RANDOM_WEATHER_WGEN
```

两组除天气训练方式外必须使用同一个 `055_00` canonical 配置。

也就是说，本轮要尽量满足：

```text
same reward
same PPO hyperparameters
same policy
same action/observation
same management constraints
same total_timesteps
same PPO seeds
same evaluation protocol

ONLY training weather regime differs
```

## 4. 历史结果的比较口径

本轮可以把已有 `055_00` 正式 YC 结果作为配置来源和背景参考，但不要默认旧结果与新 pilot 在 seed、weather schedule、evaluation set 等方面完全可直接配对。

如无法证明完全同口径：

```text
do not reuse old performance numbers as the controlled historical arm
```

而应按本轮统一 protocol 重新训练：

```text
Historical-weather control:
ppo_seed = 0,1,2

Random-weather WGEN:
ppo_seed = 0,1,2
```

这样两组才构成严格受控比较。

## 5. 先更新实验设计记录

在 smoke 前先生成/更新：

```text
results/yc_random_weather_ppo/004_03/config/canonical_yc_ppo_config.json
results/yc_random_weather_ppo/004_03/config/experiment_design.json
```

明确记录：

```text
canonical_source_config = 055_00 ... yaml
old_prompt_reward_formula = SUPERSEDED
weather_augmentation_only_change = YES
```

报告中也注明此次纠正，避免后续混淆。

## 6. 然后继续原 004_03 流程

完成配置冻结后：

```text
1. seed plumbing smoke
2. historical-weather control × ppo_seed 0/1/2
3. random-weather WGEN × ppo_seed 0/1/2
4. held-out WGEN evaluation
5. 2014–2023 observed-weather comparison
6. GO_SIGNAL / MIXED_SIGNAL / NO_SIGNAL 判定
```

其余 `004_03` 关于 weather-seed 分离、训练/评估 seed 隔离、禁止 cherry-picking、不改 runtime、不 push 等要求继续有效。

## 7. Git

本次纠正和后续实验仍遵守：

```text
git push = NO
```

除非用户明确批准。
