# 086 YC lowIC `n_epochs=3` corrected independent seed-1 smoke

This rerun corrects the seed propagation defect identified in the earlier
082--084 attempt. The effective training YAML must contain `seed: 1` and the
loaded model manifest must record the same seed. Run only 2,000 timesteps with
1K/2K checkpoints. Keep the lowIC input profile, raw/no-forecast observation,
16-action grid, reward, safety wrapper, year split, and native DSSAT automatic
irrigation unchanged.

Require complete daily files, legal actions, zero transmission mismatches,
post-DAP1 actions, at least two non-zero action pairs, and at least two
cross-year action signatures. Do not run 25K or longer training in this task.
