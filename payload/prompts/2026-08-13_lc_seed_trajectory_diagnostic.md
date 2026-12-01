# LC seed=0/1/2 DAP-aware trajectory diagnostic

## Objective

Determine whether the LC seed=1/2 smoke failures reflect a true lack of year-specific policy response, or only the coarse action-pair signature used by the earlier gate. Compare existing daily CSV outputs from LC seed=0, seed=1, and seed=2 without retraining, rerendering, or running DSSAT.

## Fixed evidence

- Site/input: LC/LCA, lowIC `CNLC0801.MZX`.
- Observation: `046_02_raw_observation`, no normalization, no weather forecast.
- Action grid: irrigation `[0,15,30,45]` mm × nitrogen `[0,40,80,120]` kg/ha.
- Existing roots only:
  - seed0: `benchmark_results/053_00_lca_lowIC_expanded_action_maskableppo` at 25K/50K/75K/100K;
  - seed1: `benchmark_results/069_01_lca_lowIC_seed1_maskableppo_smoke2k_rerun1` at 1K/2K;
  - seed2: `benchmark_results/070_02_lca_lowIC_seed2_maskableppo_smoke2k` at 1K/2K.

## Required diagnostics

For each seed/checkpoint/year, read the existing daily CSV and report:

1. complete-row and required-column checks;
2. off-grid and transmission mismatch counts when columns exist;
3. positive action rows and positive actions after DAP1;
4. unique nonzero action-pair set and its entropy;
5. coarse pair-set signature and DAP-aware ordered trajectory signature;
6. across-year distinct counts for both signatures;
7. for each checkpoint, the fraction of year pairs with different DAP-aware trajectories;
8. when two checkpoints exist for the same seed, year-wise trajectory Jaccard/change rates.

The DAP-aware signature must include `(DAP, safe irrigation, safe nitrogen)` in order, so two years with the same action-pair set but different timing are not treated as identical.

## Decision rules

- This is an audit only. Do not train, resume, rerender, run a five-scenario replay, or infer yield/WP_ET/PFP_N.
- Do not call LC cross-seed stable from this audit alone.
- Do not call a policy fully collapsed solely because the coarse pair-set signature count is one if the DAP-aware trajectory count is greater than one.
- Recommend seed=3 only if the existing evidence leaves a material ambiguity after DAP-aware analysis; otherwise recommend stopping LC seed expansion.
- Save isolated CSV/JSON outputs and an execution note; never overwrite frozen 053_00 or 053_03 artifacts.

## Execution gate

Run `py_compile` and a dry-run first. Execute one read-only single-process diagnostic in `nifty_taussig` using `/opt/gym_dssat_pdi/bin/python`. No long-running process is permitted.
