# 161 pilot post-smoke review

## Technical result

- The 2,000-timestep SYA weather-augmentation smoke exited successfully.
- Checkpoints at 1,000 and 2,000 were created.
- SYA 2014 original validation completed at both checkpoints.
- DSSAT and PPO did not produce a runtime or memory failure.

## Coverage result

The training environment sampled scenarios randomly. The reset log recorded:

| pseudo-year | scenario | reset count |
| --- | --- | ---: |
| 2005 | original | 3 |
| 2030 | early_dry | 3 |
| 2042 | mid_dry | 0 |
| 2054 | late_dry | 3 |
| 2066 | early_wet | 1 |
| 2078 | mid_wet | 2 |

Only 5 of 6 scenarios were observed during the 2K smoke. This is a smoke-test
coverage limitation, not evidence that mid-season drought is uninformative.

## Policy result boundary

The validation policy at checkpoint 2,000 used 240 mm irrigation and 240 kg/ha
nitrogen on SYA 2014, with zero reported SWFAC stress and only small N stress.
This indicates a cap-heavy early management pattern in this short smoke. The
run did not replay the final policy on all six training weather variants, so a
weather-response rate cannot yet be reported.

## Decision

- Input and runtime gates: passed.
- Six-scenario coverage gate: not passed.
- Weather-response gate: not assessed.
- Do not expand to all 54 SYA training scenarios yet.

The next pilot should use deterministic cyclic scenario sampling, guarantee at
least one complete episode per scenario, and replay the final checkpoint on all
six weather variants before any longer training decision.
