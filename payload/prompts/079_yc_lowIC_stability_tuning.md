# 079 YC lowIC late-policy-stability tuning smoke

## Objective

Test two one-factor PPO interventions for the observed YC late-checkpoint
collapse. The candidates are `clip_range=0.1` and `n_epochs=3`, each compared
with the unchanged baseline in a separate isolated 2K smoke. These tests are
diagnostic; they do not authorize 25K or 100K training.

## Frozen conditions

- YCA/YC lowIC input, seed 0, train 2004--2013 and validate 2014--2023.
- Raw 046_02 observation, no normalization and no weather forecast.
- The 16-action grid is irrigation `[0,15,30,45]` mm x nitrogen
  `[0,40,80,120]` kg/ha.
- Reward, safety wrapper, environment, native DSSAT automatic irrigation and
  all PPO parameters remain unchanged except the registered single override.
- Do not use `dssat_auto_external_n` as a training intervention.

## Candidates

1. `A_clip010`: only `clip_range=0.1` (baseline 0.2).
2. `B_nepochs3`: only `n_epochs=3` (baseline 5).

## Smoke gate

Run candidates serially in `nifty_taussig` with `/opt/gym_dssat_pdi/bin/python`.
Require 10/10 validation daily files, declared-grid actions, zero
request-to-safe/raw-to-safe/safe-to-DSSAT mismatch, at least two non-zero
action pairs, and positive actions after DAP1. The 2K cross-year signature is
reported diagnostically but is not a blocking condition because neither
intervention is active as a late-checkpoint test at 2K.

## Promotion rule

No candidate enters 25K unless the smoke is technically complete and the
candidate is selected using a pre-registered comparison. A later 25K run must
save 5K/10K/25K checkpoints, use 2014--2018 only for development selection,
and use 2019--2023 only for final testing. Full five-scenario replay is
required before making WP_ET claims. Never run 50K/75K/100K in this phase.
