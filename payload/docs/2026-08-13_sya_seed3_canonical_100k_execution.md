# SY seed3 canonical 100K execution

## Execution

Seed3 passed the 2K smoke and was then trained from scratch to 100,000 steps
under the canonical 032_22 contract: originIC, raw observations, no weather
forecast, 16 actions, and the fixed `[64,64]` PPO configuration. The run was
serial in `nifty_taussig` with `/opt/gym_dssat_pdi/bin/python`, using a fresh
076 output root. All four checkpoints were evaluated over the ten validation
years.

## Mechanism gates

All daily files and required fields were complete, and every checkpoint had
zero off-grid, requested-safe, raw-safe, and safe-DSSAT mismatches. Actions were
present after DAP1 in all ten years. However, the cross-year action signature
count was one at every checkpoint:

| checkpoint | nonzero action pairs | post-DAP1 years | cross-year signatures | all-action collapse | mechanism gate |
|---:|---:|---:|---:|---:|---:|
| 25K | 4 | 10/10 | 1 | true | fail |
| 50K | 4 | 10/10 | 1 | true | fail |
| 75K | 4 | 10/10 | 1 | true | fail |
| 100K | 5 | 10/10 | 1 | true | fail |

The 100K run therefore does not enter the corrected five-scenario replay.
No WP_ET, yield-win, or paper-freeze claim is inferred from this failed
mechanism run.

## Interpretation

The seed3 2K smoke passed, but the full run later collapsed to one
cross-year action signature. The smoke is therefore a useful early resource
gate, not a guarantee of long-horizon stability. This is a genuine canonical
seed failure, not an input or transmission error.

## Current seed accounting

- seed1: canonical 100K/replay candidate passes its mechanism gate;
- seed2: canonical 2K smoke fails (one cross-year signature);
- seed3: canonical 100K fails the same mechanism gate despite passing 2K.

Under the pre-registered maximum of two additional seed attempts, no seed4 is
started automatically. A strict two-seed cross-seed claim is not supported by
the current evidence, and SY should remain a single-seed candidate unless a
newly authorized seed policy is adopted.

## Artifacts

- Result: `benchmark_results/076_00_sya_seed3_canonical_03222_100k/076_formal_result.json`
- Checkpoint audits: `benchmark_results/076_00_sya_seed3_canonical_03222_100k/audits/`
- Prompt: `prompts/2026-08-13_sya_seed3_canonical_03222_100k.md`
- Runner: `src/run_076_sya_seed3_canonical_03222_100k.py`
