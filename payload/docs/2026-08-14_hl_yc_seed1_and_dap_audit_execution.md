# HL/YC checkpoint DAP-aware audit and matched seed=1 smoke — 2026-08-14

## Scope and safety

The registered plan was executed serially in `nifty_taussig` with `/opt/gym_dssat_pdi/bin/python`. Existing HL/YC daily outputs were audited read-only, then two isolated 2K seed=1 smokes were run. No frozen result, old runner, DSSAT replay, five-scenario evaluation, weather forecast branch, `dssat_auto_external_n`, 25K, or 100K run was started.

## Phase A: existing checkpoint audit

- Prompt: `prompts/2026-08-14_hl_yc_checkpoint_dap_aware_and_seed1_smoke.md`.
- Config: `configs/072_hl_yc_checkpoint_audit.json`.
- Runner: `src/audit_072_hl_yc_checkpoint_dap_aware.py`.
- Output: `benchmark_results/072_02_hl_yc_checkpoint_dap_aware_audit/`.
- 210 daily files inspected; 0 missing/error rows; all recorded mismatch counts were zero.

The audit confirms late checkpoint degeneration is visible in DAP-aware behavior, not only coarse pair-set signatures. HL seed0 baseline falls from 10 DAP-aware trajectories/15.4 post-DAP1 actions at 25K to 2/1.1 at 100K. YC seed0 baseline falls from 5/9.2 at 25K to 1/3.0 at 100K. HL lr=1e-4 seed0 has a valid 25K candidate but only 2 DAP-aware trajectories; YC lr=1e-4 seed0 reaches zero mean post-DAP1 actions at 25K and is not a rescue.

## Phase B: matched seed=1 2K smoke

HL changed only seed 0→1 relative to the seed0 lr=1e-4 rescue protocol. YC changed only seed 0→1 relative to the original baseline `learning_rate=3e-4`, deliberately separating seed effects from the earlier lr=1e-4 intervention.

| site/condition | 1K | 2K | decision |
|---|---|---|---|
| HL, lr=1e-4, seed1 | 5 pairs, 2 coarse signatures | 6 pairs, 3 coarse signatures, all 10 years post-DAP1 | mechanism pass; eligible for a separately approved 25K, not yet run |
| YC, baseline lr=3e-4, seed1 | 6 pairs, 2 coarse signatures | 3 pairs, 1 coarse signature, all 10 years post-DAP1 | mechanism fail; long training forbidden |

Both branches had complete daily/audit fields and zero off-grid, request-to-safe, raw-to-safe, and safe-to-DSSAT mismatch rows. `WP_ET` was unavailable from smoke summaries and was not inferred.

## Decision

HL is the only branch eligible for a separately approved 25K rescue because the seed1 lr=1e-4 setting passes the 2K mechanism gate. This is not evidence of performance improvement or cross-seed performance stability. YC baseline seed1 confirms that simply changing the seed does not solve the endpoint collapse; do not run YC 25K or add another seed before a new collapse-targeted design is approved.
