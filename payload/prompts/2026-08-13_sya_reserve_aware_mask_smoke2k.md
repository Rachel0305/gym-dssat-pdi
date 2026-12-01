# SYA seed3 reserve-aware action-mask 2K smoke

## Objective

Test whether the canonical mask allows early actions to consume the season
budget so completely that later positive actions become impossible. This is a
single-factor, 2K-only mask experiment.

## Frozen contract

- Run serially in `nifty_taussig` with `/opt/gym_dssat_pdi/bin/python`.
- SYA originIC; train 2005--2013 and validate 2014--2023.
- Raw 032_22 observations; no normalization and no weather forecast.
- Keep the 16-action grid: irrigation `[0,15,30,45]` and N `[0,40,80,120]`.
- Keep seed 3, canonical PPO kwargs (lr `3e-4`, gamma/GAE `1`, n_steps/batch
  `144`, 5 epochs, entropy `0.01`, clip `0.2`, networks `[64,64]`).
- Keep canonical 7-day minimum gaps, daily caps, DAP windows, season limits,
  reward, DSSAT input root, and split years.

## Sole intervention: reserve-aware mask

At action-selection time, before the irrigation window closes, preserve at least
one smallest positive irrigation increment (`15 mm`) in the remaining seasonal
budget. Before the fertilization window closes, preserve at least one smallest
positive N increment (`40 kg/ha`). Formally, before the window end, a candidate
positive action is legal only when its post-action remaining budget is still at
least the corresponding reserve; on the last allowed DAP the reserve is
released. The original 7-day gap, DAP, daily, and season rules remain active.

This changes only legality, not reward, observations, PPO, seed, action grid, or
DSSAT behavior. The runner must record the pre-action mask count and reserve
values for audit.

## Execution gate

1. Dry-run must verify input root, split, seed, PPO kwargs, 16-action grid, and
   canonical 7-day gap. Confirm the only intervention is reserve-aware legality.
2. Run one isolated 2K smoke with 1K and 2K checkpoints. Do not run 25K/50K/
   75K/100K or five-scenario replay.
3. For both checkpoints and all ten validation years record pre-action legal
   mask counts, daily fields, DAP-aware event signatures, all action
   transmission mismatch counts, and reserve-related legality statistics.
4. Corrected mechanism gate: daily/field complete, all transmission mismatch
   counts zero, at least three nonzero action pairs, post-DAP1 actions in at
   least eight years, and at least two distinct complete DAP+action signatures.

## Safety

Use only fresh output root `083`. If the smoke fails, record and stop. Do not
repair with entropy, reward, observation, network, learning-rate, seed,
forecast, or another mask change. Do not infer WP_ET or yield wins from smoke.
