# SYA seed3 training-weather augmentation 2K smoke

## Objective

Test whether a modest, temporally smooth weather-domain randomization during
training prevents PPO from memorizing a fixed trajectory across the nine SY
training years. This is a diagnostic only; validation weather remains original.

## Frozen contract

- Run serially in `nifty_taussig` with `/opt/gym_dssat_pdi/bin/python`.
- SYA originIC; train 2005--2013 and validate 2014--2023.
- Raw 032_22 observations; no normalization and no weather forecast features.
- Keep the 16-action grid and canonical 7-day action mask.
- Keep seed 3 and canonical PPO kwargs: lr `3e-4`, gamma/GAE `1`, n_steps/batch
  `144`, five epochs, entropy `0.01`, clip `0.2`, networks `[64,64]`.
- Keep canonical reward, action safety, DSSAT inputs, split years, and output
  audit contract.

## Sole intervention: training-weather augmentation

Only training environments receive one deterministic, reproducible perturbation
per training year. Perturb the rendered `.WTH` copy, never the source `.WTH` and
never validation weather:

- rain: multiplicative factor sampled once per 7-day block, normal around 1.0
  with sigma `0.15`, clipped to `[0.7,1.3]`;
- tmax and tmin: common additive temperature offset sampled once per 14-day
  block, sigma `1.0 C`, clipped to `[-2,2] C`;
- srad: multiplicative factor sampled once per 14-day block, sigma `0.05`,
  clipped to `[0.9,1.1]`.

All values remain finite and non-negative where required; tmax/tmin ordering is
preserved by applying the same offset. The random seed is derived from the
experiment seed and year and is recorded with source/rendered hashes and
perturbation summaries.

## Execution gate

1. Dry-run must verify source input root, train/validation split, seed, action
   grid, canonical mask, raw/no-forecast observation, and augmentation bounds.
2. Run one isolated 2K smoke with 1K and 2K checkpoints. Augmentation is active
   only for training envs; evaluation must use original validation weather.
3. Verify source `.WTH` hashes are unchanged, rendered training weather differs
   within bounds, and validation rendered weather is unperturbed.
4. Record daily fields, pre/post mask counts, DAP-aware event signatures, all
   action transmission mismatch counts, and weather perturbation manifest.
5. Corrected mechanism gate requires complete fields, all transmission mismatch
   counts zero, at least three nonzero action pairs, post-DAP1 actions in at
   least eight years, and at least two distinct complete DAP+action signatures.

## Safety

Use only fresh output root `085`. Do not modify source weather files or any old
result. Do not run 25K/50K/75K/100K or replay in this task. If the smoke fails,
record the failure and stop. Do not add forecast features, entropy changes,
mask changes, reward changes, or observation noise.
