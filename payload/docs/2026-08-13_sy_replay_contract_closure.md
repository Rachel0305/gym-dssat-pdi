# 072 SY exact replay contract closure

## Result

The exact-contract replay completed successfully for SYA/2014/checkpoint 25K:

- saved endpoint: `10803.2568359375 kg/ha`
- exact replay endpoint: `10803.0 kg/ha`
- difference: `-0.2568359375 kg/ha`
- tolerance gate (`<=0.5 kg/ha`): passed
- `next_step_allowed`: `true`

The model SHA-256 and isolated DSSAT snapshot are recorded in
`benchmark_results/072_00_sya_seed1_exact_replay_contract_audit/072_00_result.json`.
This authorizes a corrected full five-scenario replay; the old 046_06 replay
path remains blocked.

071 confirmed that the saved 070 SY2014/25K endpoint is reproducible by the direct evaluator (`10803.2568 kg/ha`) but not by the old 046_06 replay (`10901.0 kg/ha`). Code inspection showed that 046_06 imports the 042_10/040_36 lowIC wrapper, including a 240-mm season cap, late-irrigation reserve mask, and SWFAC guardrail, while 070 evaluation uses the 032_22 raw 16-action wrapper with a 160-mm cap and no such extra wrapper.

This 072 audit uses the exact 070 direct-evaluator environment and only saves a DSSAT snapshot at episode end. It runs one year/checkpoint, keeps the 0.5 kg/ha tolerance, and authorizes full replay only if the exact snapshot endpoint matches the saved endpoint.
