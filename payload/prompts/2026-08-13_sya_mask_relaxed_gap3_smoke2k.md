# SYA mask-relaxation single-factor 2K smoke

## Objective

Test whether the late cross-year action-template problem is caused by the
action mask collapsing most decision days to one legal action. Use the SY seed3
canonical run as the comparison and change only the minimum gap in the mask.

## Frozen contract

- Container `nifty_taussig`, Python `/opt/gym_dssat_pdi/bin/python`, one process.
- SYA originIC; train 2005--2013 and validate 2014--2023.
- Raw 032_22 observations, no normalization, no weather forecast.
- The 16-action grid remains irrigation `[0,15,30,45]` and N `[0,40,80,120]`.
- Seed 3 and all PPO kwargs remain the canonical values: lr `3e-4`, gamma/GAE
  `1`, n_steps/batch `144`, 5 epochs, entropy `0.01`, clip `0.2`, network
  `[64,64]`.
- Season irrigation/N limits, daily caps, DAP windows, reward, observation,
  DSSAT inputs, and evaluation years are unchanged.

## Single intervention

Only `min_days_between_irrigation` and `min_days_between_fertilization` change
from 7 to 3 in the mask and corresponding safety configuration. This is a
pre-registered mask intervention, not a reward, network, observation, weather,
or action-grid intervention.

## Execution gate

1. Run dry-run and verify the effective YAML, input root, split, seed, action
   grid, and that only the two minimum-gap values differ from the 076 baseline.
2. Run one isolated 2K smoke, saving 1K and 2K checkpoints. Do not run 25K or
   100K in this task.
3. For both checkpoints and all ten validation years record daily fields,
   mask-valid-action-count distribution, DAP-aware event signatures, legacy
   transmission mismatches, and PPO entropy/KL/clip metrics if available.
4. The candidate passes the corrected mechanism smoke only if all daily and
   transmission checks pass, at least three nonzero action pairs occur, actions
   occur after DAP1 in at least eight years, and at least two distinct complete
   DAP+action event signatures occur across years.

## Safety

Use a fresh output root. Do not overwrite 076 or any frozen result. If the
smoke fails, record the failure and stop; do not repair it by changing a second
factor and do not start long training.
