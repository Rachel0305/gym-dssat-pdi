# LC seed trajectory diagnostic execution — 2026-08-13

## Scope

This was a read-only audit of existing LC/LCA daily CSV outputs. No PPO training, resume, DSSAT run, renderer replay, or WP_ET/PFP_N inference was performed. The frozen `053_00`/`053_03` artifacts were not modified.

The audit covers seed 0 formal checkpoints (25K/50K/75K/100K), seed 0 smoke checkpoints (1K/2K), and seed 1/2 smoke checkpoints (1K/2K). It checks complete files, action-grid/transmission fields, empirical action-pair entropy, coarse pair-set signatures, and DAP-aware ordered `(DAP, irrigation, nitrogen)` trajectory signatures.

## Execution gate

- Runtime: `nifty_taussig`, `/opt/gym_dssat_pdi/bin/python`.
- `py_compile`: passed.
- dry-run: passed.
- Output: `benchmark_results/071_00_lc_seed_trajectory_diagnostic/`.
- First pass: 80 daily files, 0 missing/error rows.
- No long process and no DSSAT execution.

The final pass added LC seed=0 smoke checkpoints 1K/2K for an apples-to-apples early-training comparison. It covered 100 daily files with 0 missing/error rows.

## DAP-aware results

| seed/checkpoint | coarse pair-set signatures | DAP-aware trajectory signatures | mean pairwise trajectory Jaccard |
|---|---:|---:|---:|
| seed0 smoke 1K | 2 | 7 | 0.705 |
| seed0 smoke 2K | 1 | 8 | 0.770 |
| seed1 1K | 1 | 2 | 0.961 |
| seed1 2K | 1 | 7 | 0.813 |
| seed2 1K | 1 | 3 | 0.954 |
| seed2 2K | 1 | 2 | 0.967 |
| seed0 formal 25K | 2 | 6 | 0.807 |
| seed0 formal 50K | 1 | 2 | 0.948 |
| seed0 formal 75K | 1 | 2 | 0.948 |
| seed0 formal 100K | 1 | 2 | 0.964 |

## Decision

The coarse one-signature gate overstates total action collapse: seed1 2K has seven DAP-aware trajectories and seed0 formal checkpoints retain two. However, seed2 2K is nearly year-invariant (two trajectories and Jaccard 0.967), and seed0 100K is also nearly year-invariant. The evidence therefore supports a weaker conclusion: LC has limited year-specific trajectory diversity under the current observation/reward design, with seed-dependent early behavior; it does not prove that seed=1/2 are irrecoverable failures.

This audit does not establish cross-seed performance stability because seed1/2 have no matched long-run five-scenario metrics. Do not start seed=4 or long LC training from this audit. If a stronger stability claim is required, pre-register one matched seed=3 run with the same 2K DAP-aware gate first; otherwise retain seed0 `053_03` as the paper checkpoint and report stability/adaptation as a limitation.

## Interpretation rule

The earlier one-signature gate is a coarse action-pair-set diagnostic. A single coarse signature is not equivalent to identical day-by-day behavior. The DAP-aware trajectory result must be reported alongside it. This audit does not establish cross-seed performance stability; it only separates action diversity from an apparent pair-set collapse.
