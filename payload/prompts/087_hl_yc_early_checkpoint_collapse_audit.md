# 087 HL/YC early-checkpoint collapse audit

Perform a read-only audit of existing daily CSVs from the seed-0 and corrected
seed-1 `n_epochs=3` 2K smokes. Do not train, load a PPO model, invoke DSSAT,
or modify any source/result directory. Compare 1K versus 2K for each station
and seed using the logged safe action sequence.

Quantify per year and checkpoint: positive action count, post-DAP1 action count,
distinct positive action pairs, action entropy, action signature, final yield,
season irrigation, season nitrogen, and water/nitrogen stress summaries. Then
quantify within-seed 1K→2K changes and seed-0 versus true seed-1 differences.

The diagnostic question is whether collapse starts before 1K, appears between
1K and 2K, or is mainly a seed effect. This audit is descriptive only; it must
not relax the pre-registered cross-year signature gate.
