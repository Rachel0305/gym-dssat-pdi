# 082 HL lowIC `n_epochs=3` seed-1 stability smoke

Run only the registered HL `n_epochs=3` intervention with independent
`seed=1`, 2,000 timesteps, and checkpoints at 1K/2K. Keep the lowIC input
profile, raw/no-forecast observation, 16-action grid, reward, safety wrapper,
training/validation years, and native DSSAT automatic irrigation unchanged.

Require complete daily files, legal actions, zero requested/safe/raw/DSSAT
transmission mismatches, post-DAP1 actions, at least two non-zero action pairs,
and at least two distinct cross-year action signatures. Do not run 25K or any
longer training.
