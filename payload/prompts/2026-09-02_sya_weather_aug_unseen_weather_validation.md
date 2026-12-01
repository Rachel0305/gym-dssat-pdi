# 214 SYA weather-only online-learning and unseen-weather stability audit

## Objective

Audit whether the frozen PPO checkpoints from task 168 remain operational on
original SYA weather years that were not used in the six-scenario training
episodes. This is a read-only validation; it does not retrain or modify task
168 outputs.

## Controlled scope

- Station: SYA / SY.
- Training source: task 168, which trained PPO online over six SYA 2005-date
  weather scenarios: original, early_dry, mid_dry, late_dry, early_wet, and
  mid_wet.
- Validation weather: original SYA 2014-2023 weather files. These years are
  held out from task 168 training and are not modified.
- Primary checkpoint: 2000, fixed before reading the unseen-weather metrics.
- Diagnostic checkpoint: 1000, used only to describe checkpoint drift.
- Cultivar/genotype, soil, action grid, action mask, reward, and PPO contract
  are inherited unchanged from task 168/046_10.
- No hand-written management schedule is injected; actions are produced by
  the frozen MaskablePPO policy.

## Required outputs

1. One episode result per checkpoint and unseen year.
2. Daily action trajectories and action signatures.
3. Grid legality, episode completion, zero-management collapse, and stress
   diagnostics.
4. Checkpoint-level mean, standard deviation, and worst-year metrics.

## Interpretation boundary

This audit tests operational stability and out-of-sample behavior. It does not
prove weather causality, PPO superiority, or a universal policy. WP_ET may be
reported only after an exact Summary.OUT/ETCP replay.
