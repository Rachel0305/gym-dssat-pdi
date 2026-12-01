# YC CLI Generation and Weather QC Plan

## Stage

`003_02` — YC train-only `.CLI` generation, WSTA verification, pilot WGEN weather QC, and DSSAT smoke testing.

## Current state

The previous stage ended with `BLOCKED_WGEN_NOT_READY` because no trustworthy YC `.CLI` derived only from the 2004–2013 training years was available. No WGEN realization or PPO training was performed.

Known split:

- Train: 2004–2013
- Validation: 2014–2023
- Independent test: not available or not verified

A legacy `CNYC.CLI` was rejected because its provenance includes 2014 and is not fully documented. The 2004 YC weather record also requires special provenance checking because it contains only about 67.4 mm annual rainfall and a 257-day maximum dry spell.

## Objective

Establish a trustworthy, reproducible YC WGEN pipeline without touching PPO training:

1. Verify FileX/WSTA/weather-station mapping.
2. Verify integrity and provenance of all 2004–2013 training weather, especially 2004.
3. Build a `.CLI` from training years only using a verified DSSAT/WeatherMan-compatible method.
4. Separate and document `weather_generation_seed`.
5. Generate or capture 3–5 pilot WGEN weather realizations.
6. Verify same-seed reproducibility and different-seed variation.
7. Perform physical/statistical weather QC.
8. Run DSSAT single-season smoke tests.

## Hard constraints

- YC only.
- LC and SY remain frozen.
- HL and FQ are untouched in this stage.
- No PPO training.
- No changes to PPO algorithm, reward, action space, observations, or training budget.
- No use of 2014–2023 to estimate `.CLI` parameters.
- Do not fabricate `.CLI` parameters.
- Do not overwrite production inputs or historical results.

## Key gates

### Gate A — WSTA mapping

Confirm the actual YC FileX `WSTA`, historical weather prefix, expected `.CLI` station ID, experiment number, and runtime lookup path.

### Gate B — Weather integrity

Audit all 2004–2013 daily records. Resolve whether the 2004 low rainfall and long dry spell represent valid complete observations, a seasonal-only dataset, missing data converted to zero, unit issues, or another preprocessing artifact.

### Gate C — Train-only `.CLI`

Create `CNYC.CLI` only from 2004–2013 using an auditable DSSAT WeatherMan/WGEN-compatible workflow. Record input hashes, tool/version, output hash, and generation method.

### Gate D — Seed contract

Test `weather_generation_seed = 101–105`. Same seed must reproduce the same generated daily weather where capture/export is possible; different seeds must create measurable differences.

### Gate E — Pilot weather QC

Generate/capture 3–5 new WGEN realizations and compare rainfall, wet/dry spells, Tmax, Tmin, solar radiation, and wet-day/dry-day behavior with historical training weather.

### Gate F — DSSAT smoke

At least three pilot realizations must complete a full YC single-season DSSAT run without PPO.

## PASS condition

`PASS_WGEN_READY` requires all gates to pass. Otherwise report the most specific blocker, such as `BLOCKED_WSTA_MAPPING`, `BLOCKED_WEATHER_INTEGRITY`, `BLOCKED_CLI_GENERATION`, `BLOCKED_CLI_PROVENANCE`, `BLOCKED_WGEN_RUNTIME`, or `BLOCKED_WEATHER_QC`.

## Next stage after PASS

Only after `PASS_WGEN_READY` should the project decide the final weather-bank size and compare historical-weather PPO training with weather-augmented PPO training under equal training budgets and fixed evaluation conditions.
