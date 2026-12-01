# SY seed3 canonical smoke execution

SY seed3 was evaluated under the same canonical 032_22 raw 16-action contract
as seed1: originIC, 2005--2013 training years, 2014--2023 validation years,
no normalization, no weather forecast, and PPO `[64,64]` with the fixed
hyperparameters. The run used `nifty_taussig` and
`/opt/gym_dssat_pdi/bin/python`, serially, for 2K steps only.

## Gate result

| checkpoint | nonzero action pairs | post-DAP1 years | cross-year signatures | transmission mismatches | mechanism gate |
|---:|---:|---:|---:|---:|---:|
| 1K | 5 | 10/10 | 2 | 0 | pass |
| 2K | 5 | 10/10 | 2 | 0 | pass |

Daily files and required audit fields were complete; off-grid, requested-safe,
raw-safe, and safe-DSSAT mismatches were all zero. The smoke therefore permits
the next long-validation decision, but it is not itself a full cross-seed
performance result.

## Seed accounting

- seed1: canonical smoke/100K replay candidate already available;
- seed2: canonical 2K smoke failed due to one cross-year action signature;
- seed3: canonical 2K smoke passed.

The seed2 failure remains part of the report. Seed1 and seed3 must still be
carried through the same checkpoint/replay protocol before claiming a completed
cross-seed SY result.

## Artifacts

- Result: `benchmark_results/075_00_sya_seed3_canonical_03222_smoke2k/075_00_smoke_result.json`
- Prompt: `prompts/2026-08-13_sya_seed3_canonical_smoke2k.md`
- Runner: `src/run_074_sya_seed2_canonical_smoke2k.py`
