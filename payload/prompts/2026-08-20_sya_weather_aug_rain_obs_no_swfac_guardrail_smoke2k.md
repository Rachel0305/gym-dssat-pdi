# 174 SYA weather augmentation: SWFAC guardrail reward ablation

## Objective

Test whether the SWFAC process penalty is a major cause of the fixed cross-scenario PPO schedule.

## Control and only change

- Control: task 172, including direct current DSSAT `rain` observation and the original 7-day irrigation interval.
- Station: SYA only; six RAIN-only scenarios; all physically simulate source year 2005.
- Keep cultivar, soil, weather inputs, observation, action grid, action mask, PPO settings, seed, and total timesteps unchanged from task 172.
- Keep terminal yield, water cost, nitrogen cost, water-stress relief, nitrogen-stress relief, and reward scaling unchanged.
- **Only reward change:** disable the SWFAC guardrail process penalty (`threshold=0.05`, `coef=50`).
- Keep the DAP90 late-irrigation reserve and all safety limits unchanged.

This is a diagnostic reward ablation, not a recommendation to remove the guardrail from the final management problem.

## Training and evaluation

- MaskablePPO, seed 0, 2,000 timesteps; checkpoints 1,000 and 2,000.
- Require the existing physical weather-response gate.
- Record actual current-state weather (`source_year=2005`, `weather_variant`, `weather_yrdoy`, `rain/srad/tmax/tmin`), action sequence, action-change rate after DAP1, and guardrail-disabled provenance.
- Refuse to overwrite existing output.

## Decision rule

Compare task 174 against task 172. If disabling the guardrail changes action timing or restores weather-variant action differences, the guardrail is a contributor to policy fixation. If actions remain fixed, the next candidate is the combination of terminal-only yield credit and immediate resource costs.
