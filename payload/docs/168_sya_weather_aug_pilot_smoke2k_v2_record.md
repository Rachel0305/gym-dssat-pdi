# 168 SYA corrected weather augmentation PPO smoke

- Scope: SYA only; one cultivar/soil input set; six RAIN-only scenarios.
- Simulation year: 2005 for every scenario; scenario key is not a DSSAT year.
- Training: MaskablePPO, seed 0, 2000 timesteps; checkpoints 1000 and 2000.
- Physical gate passed before training: `True`.
- Validation executed: `False`.
- Training status: `completed`.
- Action response passed: `True`.
- Training inventory: `benchmark_results/168_sya_weather_aug_pilot_smoke2k_v2/evaluation/032_22_training_checkpoint_inventory.csv`.
- Action summary: `benchmark_results/168_sya_weather_aug_pilot_smoke2k_v2/evaluation/168_action_change_summary.csv`.
