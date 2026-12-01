# 004_22 YC isolated SRAD-floor weather-only pilot

## Objective

Resolve the exact installed DSSAT-PDI source/build identity, then, only if that gate passes, run a minimal paired weather-only smoke testing a single SRAD lower-bound change in an isolated copy. This is a continuation of the 004_21 design, not a crop experiment.

## Hard boundaries

- No PPO training, checkpoint loading, policy evaluation, or model update.
- No DSSAT crop simulation or yield/management result collection.
- No changes to canonical runtime, container configuration, CNYC.CLI, fitting CSV, 004_17 archive, or previous experiment results.
- No weather generation before source identity and `DailyWeatherCheck` are verified.
- Do not infer the patched runtime from the upstream v4.8.0.24 tag alone.
- No commit or push.
- All task files and any eventual isolated pilot artifacts stay under this task's project paths.

## Phase 1: read-only source/build gate

Record the container/package version, `dscsm048` SHA256, wrapper SHA256, debug source paths, and the presence/hash of the exact matching `Weather/WGEN.for` and `DailyWeatherCheck` implementation. The expected runtime package revision is `4.8.0.24+2~a4ae650-1` and its debug source root is `/home/gymdev/gym_dssat_pdi/dssat-pdi-4.8.0.24+2~a4ae650`.

Do not call `run_dssat` as a version probe. Do not execute any simulator during Phase 1. Search only the known package/source roots. Record every command and raw output.

The gate passes only if:

1. Exact patched `WGEN.for` and `DailyWeatherCheck` source are available and hashed.
2. The package metadata identifies the expected revision and the source/build relationship is documented well enough to bind those files to the installed executable.
3. The matching check source confirms what happens to SRAD/PAR after WGEN, including the binary's 0.1 diagnostic string.
4. An isolated candidate runtime can be prepared without modifying canonical files or the container.

If any condition is not met, set `pilot_status=BLOCKED_SOURCE_GATE`, write the evidence and stop. Do not generate weather.

## Phase 2: conditional weather-only smoke

Only after a passing gate, create an isolated runtime/source copy under the task result directory. The treatment may change only the WGEN SRAD lower-bound rule. Preserve CLI bytes, fitting parameters, RSEED1, crop-year/date/station context, rainfall process, wet/dry state, Tmax/Tmin parameters, RNG, SRAD upper bound, and all runtime options.

Use one paired context and one RSEED1 for the first smoke, with one process at a time and RSS below 2048 MiB. Capture and archive actual runtime daily weather immediately. Do not run a crop simulation. If the available mechanism necessarily advances a DSSAT crop episode to produce weather, this task must stop for a new explicit scope decision rather than run that episode.

The candidate floor may be 0.1 MJ m-2 d-1 only if exact `DailyWeatherCheck` source proves it is valid and does not reapply the old astronomical bound. Otherwise stop and return to design; do not invent a floor.

Smoke checks: source/build and configuration hashes; identical dates/row counts; RAIN/TMAX/TMIN identical day by day; SRAD differences only where the lower bound changes; low-tail occurrence and fitting-only metrics; canonical-series hashes; repeatability if the design allows a second deterministic replay without exceeding the resource cap.

If any non-SRAD variable changes, stop and mark the one-factor gate failed. No expansion, PPO retraining, or formal observed-weather tuning is authorized by a passing smoke.

## Outputs

- `prompt_02/004_22_yc_isolated_srad_floor_weather_only_pilot.md`
- `src/run_004_22_yc_isolated_srad_floor_weather_only_pilot.py`
- `results/yc_random_weather_ppo/004_22_yc_isolated_srad_floor_weather_only_pilot/`
- `docs/yc_random_weather_004_22_isolated_srad_floor_weather_only_pilot.md`

The initial runner is a read-only source/build gate. It must not invoke WGEN or DSSAT. A failed gate is a valid task stop with `pilot_status=BLOCKED_SOURCE_GATE`.
