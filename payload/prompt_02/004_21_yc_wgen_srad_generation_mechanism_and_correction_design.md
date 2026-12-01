# 004_21 YC WGEN SRAD generation mechanism audit and multivariate correction design

## Objective

Read-only audit of the active YC WGEN SRAD mechanism and design of a fitting-only weather correction pilot. Use the frozen 2004-2013 fitting CSV, frozen CNYC.CLI, 004_17 provenance, 004_20 diagnosis, runtime binary/source evidence, and DSSAT v4.8.0.24 source. Do not generate weather or change any existing experiment.

## Hard boundaries

- Do not run WGEN, DSSAT, PPO, crop simulation, or weather-generation experiments.
- Do not load checkpoints, generate weather, modify CLI/config/source/runtime/archive, or change prior results.
- Do not fit or select correction parameters using Observed 2014-2023. Use those years only as previously disclosed diagnostic context.
- Do not commit or push.
- Write new task artifacts only under the 004_21 prompt, source, docs and results paths.

## Required audit

1. Verify frozen fitting CSV and CNYC.CLI SHA256 before calculating anything.
2. Recompute monthly SRAD dry/wet mean and sample SD, all-day mean, and compare with CLI SDMN/SDSD/SWMN/SWSD/SAMN.
3. Trace runtime WGEN: monthly interpolation and correction, rainfall occurrence and amount, wet/dry selection, SRAD/TMAX/TMIN residual process, bounds, post-generation weather checking, and random-stream order.
4. Distinguish source-confirmed behavior from binary strings, inferences, and unknown patch-level details. Never substitute generic WGEN conventions for source evidence.
5. Calculate only low-tail probabilities that follow deterministically from the confirmed hard bound. Do not report numeric probabilities for stateful cases without a valid state-conditioned calculation.
6. Compare correction families using only fitting weather and mechanism evidence; recommend the least invasive defensible weather-only pilot. No correction is implemented in this task.

## Deliverables

- `src/run_004_21_yc_wgen_srad_generation_mechanism_and_correction_design.py`
- `results/yc_random_weather_ppo/004_21_yc_wgen_srad_generation_mechanism_and_correction_design/`
- `docs/yc_random_weather_004_21_wgen_srad_generation_mechanism_and_correction_design.md`
- `wgen_runtime_srad_generation_chain.md`
- `srad_cli_parameter_audit.csv`
- `theoretical_low_srad_probability.csv` with explicit `ZERO_BY_HARD_BOUND` or `NOT_COMPUTED_STATE_DEPENDENT` status
- `weather_variable_dependency_chain.md`
- `correction_candidate_comparison.csv`
- `weather_only_pilot_design.md`
- `decision.json`

## Stop condition

Finish this mechanism/design audit only. Do not start the weather-only pilot or any 004_22 task.
