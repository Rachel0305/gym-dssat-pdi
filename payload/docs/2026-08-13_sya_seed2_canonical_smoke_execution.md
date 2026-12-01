# SY seed2 canonical smoke execution

## Contract

This was an isolated 2K smoke for `seed=2`, using the canonical 032_22 raw
16-action SY contract: originIC inputs, 2005--2013 training years,
2014--2023 validation years, no normalization, no weather forecast, and PPO
`[64,64]` with the fixed 070 hyperparameters. It ran serially in
`nifty_taussig` with `/opt/gym_dssat_pdi/bin/python`. No long training was
started.

## Result

The container dry-run and model loading passed. Both checkpoints produced ten
complete validation daily files, and all transmission checks were clean:

- off-grid action rows: 0
- requested-to-safe mismatch: 0
- raw-to-safe mismatch: 0
- safe-to-DSSAT mismatch: 0
- actions after DAP1: 10/10 years

However, both 1K and 2K had only one cross-year action signature:

| checkpoint | nonzero action pairs | cross-year signatures | all-action collapse | mechanism gate |
|---:|---:|---:|---:|---:|
| 1K | 4 | 1 | true | fail |
| 2K | 3 | 1 | true | fail |

The strict pre-registered gate therefore set `next_step_allowed=false`. No
25K, 50K, 75K, 100K training or five-scenario replay was launched.

## Interpretation

This does not show that SY seed2 can never recover at a later checkpoint; it
shows that the agreed low-cost smoke gate does not support spending resources
on long training for this seed/configuration. It also means seed1 and seed2 do
not yet constitute a completed same-contract cross-seed validation. SY should
not be fully frozen on the basis of seed1 plus this failed seed2 smoke.

## Artifacts

- Output: `benchmark_results/074_00_sya_seed2_canonical_03222_smoke2k`
- Result: `benchmark_results/074_00_sya_seed2_canonical_03222_smoke2k/074_smoke_result.json`
- Prompt: `prompts/2026-08-13_sya_seed2_canonical_smoke2k.md`
- Runner: `src/run_074_sya_seed2_canonical_smoke2k.py`
