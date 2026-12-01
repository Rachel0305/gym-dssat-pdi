# 2026-08-07 stress-response reward branch 058/059

## Decision

The weather-forecast branch 056/057 is kept as written but paused. The next priority is reward-only PPO retraining.

## Rationale

The current strongest simple baseline is the external auto-N threshold controller, especially the low NSTRES threshold variant. This suggests that the key missing PPO signal may not be future weather, but process-level stress response:

- respond to water stress with irrigation;
- respond to nitrogen stress with fertilizer;
- avoid applying water or nitrogen when stress is absent;
- reduce persistent stress days.

Earlier reward variants showed that naive reward shaping can push PPO toward early dumping. Therefore 058/059 do not simply reward fertilizer or irrigation. They add a balanced local reward:

- response bonus under stress;
- missed-response penalty under stress;
- low-stress resource-use penalty;
- post-step stress penalty;
- DAP1 positive-action penalty.

## Scope

058/059 intentionally do not change:

- observation variables;
- weather forecast features;
- action grid;
- train/validation years;
- seed;
- first-pass safety constraints.

If 058/059 fail, then the next controlled branch can test one additional factor, such as relaxing the DAP90 nitrogen cutoff or returning to the forecast branch. Do not combine reward change and forecast change until reward-only performance is known.
