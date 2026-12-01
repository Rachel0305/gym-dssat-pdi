# 173 SYA weather augmentation: one action-mask rule sensitivity

## Objective

Test whether the fixed no-op behavior and weak weather-dependent action response are caused by the seven-day minimum irrigation interval in the action mask.

## Control and only change

- Control: task 172, which appends current DSSAT `rain` to the observation.
- Station: SYA only.
- Six RAIN-only scenarios, all physically simulate source year 2005.
- Keep cultivar, soil, planting date, weather files, reward, action grid, PPO settings, seed, and total timesteps unchanged from task 172.
- Keep minimum fertilization interval at 7 days.
- Keep seasonal irrigation/N limits, DAP ranges, DAP90 late-irrigation reserve, and daily dose limits unchanged.
- **Only action-mask change:** `min_days_between_irrigation: 7 -> 1`.

This is a causal sensitivity smoke, not a production-management recommendation. The purpose is to test whether the post-irrigation forced no-op interval is a major contributor to behavioral collapse.

## Training and evaluation

- MaskablePPO, seed 0, 2,000 timesteps; checkpoints 1,000 and 2,000.
- Require the existing physical weather-response gate.
- Record pre-action legal-action count, actual current-state weather (`source_year=2005`, `weather_variant`, `weather_yrdoy`, `rain/srad/tmax/tmin`), action sequence, and action-change rate after DAP1.
- Refuse to overwrite existing output.

## Decision rule

Compare task 173 against task 172. If legal-action counts increase and weather-variant action response increases, the seven-day irrigation mask is a confirmed contributor. If behavior remains fixed, prioritize reward credit assignment and the remaining mask constraints; do not conclude that all action masks are irrelevant.
