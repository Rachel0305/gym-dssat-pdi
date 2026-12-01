# 098_00 FQ early-checkpoint replay (2K/5K/10K)

- 只读复用 097 模型；未训练、未使用 external-N。
- 原始 10 年 replay 用于 endpoint oracle；corrected 2018 单独作为输入 provenance。

## Five-scenario summaries

- `{'checkpoint': 2000, 'rows': 50, 'ppo_win_counts': {'PFP_N_kg_kg': 0, 'WP_ET_kg_m3': 0, 'grain_yield_kg_ha': 2}, 'ppo_site_mean': {'scenario': 'ppo', 'grain_yield_kg_ha': 8043.1, 'WP_ET_kg_m3': 2.241, 'PFP_N_kg_kg': 33.519999999999996, 'actual_irrigation_mm': 240.0, 'actual_nitrogen_kg_ha': 240.0}, 'season_summary': 'benchmark_results/098_00_fqa_ncost25_early_checkpoint_replay_2k_5k_10k/tables/ckpt2000/098_00_ckpt2000_season_summary.csv', 'metric_gaps': 'benchmark_results/098_00_fqa_ncost25_early_checkpoint_replay_2k_5k_10k/tables/ckpt2000/098_00_ckpt2000_metric_gaps.csv'}`
- `{'checkpoint': 5000, 'rows': 50, 'ppo_win_counts': {'PFP_N_kg_kg': 0, 'WP_ET_kg_m3': 0, 'grain_yield_kg_ha': 3}, 'ppo_site_mean': {'scenario': 'ppo', 'grain_yield_kg_ha': 8106.3, 'WP_ET_kg_m3': 2.287, 'PFP_N_kg_kg': 33.769999999999996, 'actual_irrigation_mm': 222.0, 'actual_nitrogen_kg_ha': 240.0}, 'season_summary': 'benchmark_results/098_00_fqa_ncost25_early_checkpoint_replay_2k_5k_10k/tables/ckpt5000/098_00_ckpt5000_season_summary.csv', 'metric_gaps': 'benchmark_results/098_00_fqa_ncost25_early_checkpoint_replay_2k_5k_10k/tables/ckpt5000/098_00_ckpt5000_metric_gaps.csv'}`
- `{'checkpoint': 10000, 'rows': 50, 'ppo_win_counts': {'PFP_N_kg_kg': 0, 'WP_ET_kg_m3': 2, 'grain_yield_kg_ha': 3}, 'ppo_site_mean': {'scenario': 'ppo', 'grain_yield_kg_ha': 8162.7, 'WP_ET_kg_m3': 2.3890000000000002, 'PFP_N_kg_kg': 34.03, 'actual_irrigation_mm': 178.5, 'actual_nitrogen_kg_ha': 240.0}, 'season_summary': 'benchmark_results/098_00_fqa_ncost25_early_checkpoint_replay_2k_5k_10k/tables/ckpt10000/098_00_ckpt10000_season_summary.csv', 'metric_gaps': 'benchmark_results/098_00_fqa_ncost25_early_checkpoint_replay_2k_5k_10k/tables/ckpt10000/098_00_ckpt10000_metric_gaps.csv'}`

- 097 的严格 gate 状态不在本任务中修改。
