# 128 配置层级纠正说明

复核 128 时发现：128 只修改了 `engine.load_config()` 返回的上层 reward，但实际环境随后通过 `direct_ppo.build_env_config()` 从 `config_all_year_direct_action_safe_ppo.yaml` 生成 runtime reward。因此 128 的训练没有可靠地应用 water/nitrogen cost=0.5 倍，128 结果不作为有效 reward 实验结论。

修正版改为在 `direct_ppo.build_env_config()` 完成后直接修改 runtime reward，并在 dry-run 中核验：

- `water_cost=0.10 → 0.05`；
- `nitrogen_cost=0.25 → 0.125`。

修正版实验编号为 129；128 保留为失败的配置层级尝试，不用于论文或模型选择。
