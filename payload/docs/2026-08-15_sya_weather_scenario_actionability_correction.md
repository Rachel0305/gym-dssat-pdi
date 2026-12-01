# 120 号天气情景诊断的管理模式更正

## 更正原因

120 号 prompt 和初版执行记录曾把环境写成“DSSAT native automatic irrigation”。这一定义是错误的，容易造成“自动灌溉和 PPO 同时决策”的误解。

## 实际执行模式

120 runner 继承了 `run_free_timing_stress_aware_ppo_dqn_smoke_032_00.make_env`。其底层 `run_all_year_direct_action_safe_ppo.make_base_env` 调用：

```text
build_env_args(..., linked_management=True)
```

`ppo_safe_rendering.set_management_modes_for_treatment` 随后把 DSSAT 管理行设为：

```text
IRRIG=L, FERTI=L
```

这表示灌溉/施肥管理由 PPO linked-management 动作联动控制。native DSSAT automatic irrigation 并未在 120 runner 中启用。

## 对结果的影响

- 120 rerun3 的 72 条轨迹仍可作为“PPO linked-management 下的天气情景可行动性诊断”。
- 不能把它解释为“native automatic irrigation 已经替 PPO 做了灌溉，所以 PPO 没有天气响应”。
- 原执行记录中关于“自动灌溉遮蔽天气差异”的表述撤回。
- 120 仍不是正式 PPO 性能结果：只测试 SY、6 个状态、固定 N=0、7 天天气扰动和 14 步短期延续，不能替代全季五情景 replay。

## 后续原则

native DSSAT automatic irrigation 只作为独立比较情景；PPO 实验使用 `IRRIG=L, FERTI=L`。后续 prompt、配置和论文记录必须显式写出该区别。
