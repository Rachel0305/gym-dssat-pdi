# HL seed=1, lr=1e-4 25K rescue

## Scope

Extend only the already passed `072_00_hla_lowIC_lr1e4_seed1_maskableppo_smoke2k` branch from 2K to 25K total steps. This is a single-seed mechanism rescue, not a paper checkpoint selection and not a performance claim.

## Fixed contract

- Container `nifty_taussig`, `/opt/gym_dssat_pdi/bin/python`, one process.
- HL lowIC `HL/CNHL0701_corrected_IC123.MZX`; train 2004--2013, validation 2014--2023.
- Seed 1; only PPO intervention is `learning_rate=1e-4` inherited from the passed 072 smoke.
- PPO: gamma=1, gae_lambda=1, n_steps=144, batch_size=144, n_epochs=5, ent_coef=.01, clip_range=.2, network `[64,64]`.
- Raw `046_02_raw_observation`, no normalization, no forecast, 16 actions I `[0,15,30,45]` × N `[0,40,80,120]`.

## Execution

Resume the passed 2K model with `reset_num_timesteps=false` to 25K total steps. Save checkpoints at 5K, 10K and 25K in a fresh `benchmark_results/073_00_hla_lowIC_lr1e4_seed1_rescue25k/` root. Do not overwrite 072 or 064 artifacts.

## Gate and stopping

At each checkpoint require complete 10-year daily outputs, legal grid, zero request-to-safe/raw-to-safe/safe-to-DSSAT mismatch, at least 3 nonzero action pairs, post-DAP1 action in at least 8 years, and at least 2 DAP-aware ordered trajectory signatures. If a checkpoint fails, keep it as evidence but continue only to the preregistered next checkpoint; do not extend beyond 25K.

No 50K/75K/100K, no five-scenario replay, no WP_ET inference from training summaries, no weather forecast, and no `dssat_auto_external_n`.

## Decision after completion

Report all three checkpoints. A pass only establishes mechanism viability for this seed; it does not establish cross-seed performance stability or authorize 100K. Any next 25K replay or independent seed requires a new approval.
