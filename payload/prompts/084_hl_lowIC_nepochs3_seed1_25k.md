# 084 HL lowIC `n_epochs=3` seed-1 25K continuation

Continue the independently smoke-validated HL `n_epochs=3`, `seed=1`
candidate to exactly 25,000 timesteps with checkpoints at 5K/10K/25K. Keep the
lowIC input profile, raw/no-forecast observation, 16-action grid, reward,
safety wrapper, train/validation split, and native DSSAT automatic irrigation
unchanged. This is the only station allowed to continue because its strict 2K
cross-seed smoke passed.

Record action diversity, transmission audits, loaded PPO kwargs, memory use,
and checkpoint metrics. Do not run five-scenario replay in this training step,
and do not start 50K/75K/100K. A later native-automatic-irrigation replay is
required before making any WP_ET claim.
