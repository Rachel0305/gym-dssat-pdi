# SYA seed3 entropy-coefficient single-factor 2K smoke

## Objective

Test whether the late cross-year policy template is primarily caused by
insufficient PPO exploration. This is an isolated 2K diagnostic. The canonical
SY seed3 contract is restored, and only the PPO entropy coefficient changes.

## Frozen contract

- Run serially in `nifty_taussig` with `/opt/gym_dssat_pdi/bin/python`.
- SYA originIC; train 2005--2013 and validate 2014--2023.
- Raw 032_22 observations; no normalization and no weather forecast.
- Keep the 16-action grid: irrigation `[0,15,30,45]` and N `[0,40,80,120]`.
- Keep seed 3, learning rate `3e-4`, gamma/GAE `1`, n_steps/batch `144`,
  five epochs, clip `0.2`, and policy/value networks `[64,64]`.
- Keep the canonical action mask exactly: season limits, daily caps, DAP
  windows, and minimum gaps of 7 days for both irrigation and fertilization.
- Keep the canonical reward, input root, split years, and evaluation protocol.

## Sole intervention

Change only `ent_coef` from `0.01` to `0.03`. Do not change the action mask,
reward, observation, action grid, learning rate, network, seed, or weather
features.

## Execution gate

1. Run dry-run and verify the effective YAML. Confirm that the only difference
   from the canonical 032_22 configuration is `ppo.ent_coef=0.03`.
2. Run one isolated 2K smoke, saving 1K and 2K checkpoints. Do not run 25K,
   50K, 75K, 100K, or five-scenario replay in this task.
3. For both checkpoints and all ten validation years record loaded PPO kwargs,
   daily fields, mask-valid-action-count distribution, legacy pair-set
   signatures, DAP-aware complete event signatures, and all transmission
   mismatch counts.
4. The corrected mechanism smoke passes only if daily/field checks pass,
   transmission mismatch counts are all zero, at least three nonzero action
   pairs occur, post-DAP1 actions occur in at least eight years, and at least
   two complete DAP+action event signatures occur across years.

## Safety

Use only the fresh `080` output root. Never overwrite 076, 078, or 079. If the
smoke fails, record the failure and stop; do not repair it with a second factor
or start long training. WP_ET and yield claims are not inferred from smoke
outputs.
