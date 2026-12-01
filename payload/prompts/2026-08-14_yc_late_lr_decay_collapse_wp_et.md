# YC late-checkpoint collapse and WP_ET stabilization experiment

## Objective

Test one intervention for the YC/YCA lowIC PPO candidate: keep the learning
rate at `3e-4` through timestep `10,000`, then linearly decay it to `1e-4` at
`25,000`. The purpose is to reduce late policy collapse and improve water-use
efficiency (`WP_ET`) without changing the decision problem.

## Frozen conditions

- Station/site: `YCA` / `YC`; input profile `lowIC`.
- Seed: `0` (the current best-comparable YC seed).
- Training years: 2004--2013; validation years: 2014--2023.
- Raw 046_02 observation; no normalization and no weather forecast features.
- The 16-action grid is `[0,15,30,45] mm` irrigation x
  `[0,40,80,120] kg/ha` nitrogen.
- Reward, safety wrapper, episode logic, and native DSSAT automatic irrigation
  are unchanged. Do not use `dssat_auto_external_n`.
- Preserve all baseline PPO hyperparameters and policy architecture; only the
  learning-rate schedule is changed.

## Execution gates

1. Run a container dry-run with `/opt/gym_dssat_pdi/bin/python` and verify the
   input root, MZX, years, seed, action grid, and effective PPO kwargs.
2. Run only a 2K smoke with checkpoints at 1K and 2K. Require ten validation
   years with complete daily outputs, zero action-grid/off-grid and
   request-to-safe/raw-to-safe/safe-to-DSSAT mismatches, positive actions after
   DAP1, and at least two distinct year-level action signatures with at least
   three non-zero action pairs. If the gate fails, stop and do not run 25K.
3. If the 2K gate passes, run one isolated 25K training with checkpoints at
   5K, 10K, and 25K. Do not run 50K, 75K, or 100K in this experiment.
4. For the 25K candidate, perform a full ten-year validation and an isolated
   five-scenario replay before making any claim about yield, `WP_ET`, or
   `PFP_N`. Report wins/gaps against the four non-PPO scenarios. Never infer
   `WP_ET` from a yield summary that lacks ETCP.

## Provenance and safety

Use a new output root under `benchmark_results/077_00_*`; never overwrite the
frozen 055 outputs or old runners. Record the schedule, effective kwargs,
checkpoint/action audits, runtime, memory, failures, and the explicit reason
for stopping. A failed smoke or replay-provenance mismatch blocks promotion.
