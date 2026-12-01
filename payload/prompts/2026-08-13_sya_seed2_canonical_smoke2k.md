# 074 SY seed2 canonical 032_22 smoke

## Purpose

Run an independent `seed=2` 2K smoke under exactly the canonical SY contract
used by the 070 seed1 continuation and 071/072 replay closure. This is the
first clean same-contract cross-seed check against seed1.

## Fixed contract

- Container `nifty_taussig`; interpreter `/opt/gym_dssat_pdi/bin/python`.
- originIC SY inputs; train years 2005--2013; validation years 2014--2023.
- raw observation, no normalization, no weather forecast.
- 16-action grid: irrigation `[0,15,30,45]` mm × N `[0,40,80,120]` kg/ha.
- Use `run_five_site_half_split_stress_aware_maskableppo_batch_032_22` and its
  `base.make_env` directly. Do not import or patch 042_10/040_36.
- PPO kwargs: lr 3e-4, gamma 1, gae lambda 1, n_steps/batch 144, epochs 5,
  entropy 0.01, clip 0.2, policy/value MLP `[64,64]`.
- Train only 2,000 steps and save 1K/2K checkpoints. No 25K/100K mode exists
  in this runner.

## Smoke gate

Require ten validation daily files, all required action audit fields, zero
off-grid/request-safe/raw-safe/safe-DSSAT mismatches, at least three nonzero
action pairs, actions after DAP1 in at least eight years, and at least two
cross-year action signatures. If any gate fails, do not start long training.

## Output

Write only to `benchmark_results/074_00_sya_seed2_canonical_03222_smoke2k` and
record the effective loaded PPO kwargs, model hashes, gate results, and the
explicit long-training decision.
