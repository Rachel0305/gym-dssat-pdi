# HL/YC checkpoint DAP-aware audit and matched seed=1 2K smoke

## Objective

Diagnose late-training policy collapse in HL and YC, then test whether a matched independent seed can leave the collapsed basin. Only one factor may change in each smoke: random seed `0 -> 1`.

## Fixed protocols

- Runtime: container `nifty_taussig`, `/opt/gym_dssat_pdi/bin/python`, one process.
- HL: lowIC `HLA/CNHL0701_corrected_IC123.MZX`, train 2004--2013, validate 2014--2023, PPO `learning_rate=1e-4`, `[64,64]`, gamma=1, gae=1, n_steps=144, batch=144, n_epochs=5, ent_coef=.01, clip=.2.
- YC: lowIC `YCA/CNYC0801.MZX`, train 2004--2013, validate 2014--2023, PPO baseline `learning_rate=3e-4`, `[64,64]`, otherwise identical.
- Both: raw `046_02_raw_observation`, no normalization, no forecast, 16 actions I `[0,15,30,45]` × N `[0,40,80,120]`.

## Phase A: read-only checkpoint audit

Audit existing daily CSVs for formal seed0 roots, rescue roots, and prior seed1 smoke roots. Report required-field completeness, grid and transmission mismatch, positive actions, actions after DAP1, empirical action-pair entropy, coarse pair-set signatures, and ordered DAP-aware `(DAP, irrigation, nitrogen)` trajectory signatures. Never infer WP_ET or performance from smoke summaries.

## Phase B: matched seed=1 smoke

Run dry-run, then HL and YC serially at 2,000 steps with checkpoints 1,000 and 2,000. Use fresh output roots under `benchmark_results/072_*`; never overwrite 054/055/064/065/066/068. Stop after each 2K result.

Mechanism gate at 2K: 10/10 daily files and required fields; zero off-grid/request-safe/raw-safe/safe-DSSAT mismatches; >=3 nonzero pairs; post-DAP1 actions in >=8 years; >=2 DAP-aware trajectory signatures. A single coarse pair-set signature is a warning, not proof of identical day-level behavior.

No 25K, 100K, five-scenario replay, weather forecast, or `dssat_auto_external_n` in this phase. WP_ET is unavailable unless an independently verified same-definition ETCP is present.

## Decisions

- A smoke pass permits at most one separately approved 25K rescue per station; it does not prove cross-seed performance stability.
- A smoke failure forbids long training for that branch.
- Do not select a paper checkpoint from this phase.
