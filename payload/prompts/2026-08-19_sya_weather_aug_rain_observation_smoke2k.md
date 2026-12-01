# 172 SYA weather augmentation: direct rain observation only

## Objective

Run the first causal smoke test for the PPO fixed-policy diagnosis. Add the current DSSAT `rain` state as one additional observation dimension and test whether the policy produces more weather-dependent management actions.

## Scope

- Station: SYA only.
- Six weather variants: `original`, `early_dry`, `mid_dry`, `late_dry`, `early_wet`, `mid_wet`.
- Every variant must simulate physical/source year 2005. Scenario keys are selectors only.
- Weather input: reuse the task-166 fixed-format RAIN-only scenario bank.
- Cultivar, soil, planting date, management defaults, reward, action grid, action mask, and PPO hyperparameters must remain unchanged from task 170.
- The only learning-environment change is appending the current raw DSSAT `rain` state to the observation vector.
- Use the actual current environment state (`env.unwrapped._state['rain']`) for the appended value and for daily weather records. Do not populate scenario weather columns from clean 2005–2010 weather by internal scenario key.

## Training

- MaskablePPO, seed 0, 2,000 timesteps.
- Checkpoints: 1,000 and 2,000.
- Keep `ent_coef=0.02`, learning rate, gamma, GAE, rollout length, batch size, epochs, and clip range identical to task 170.
- Require the existing physical weather-response gate before training.
- Refuse to overwrite any existing output.

## Required outputs

- Configuration and prompt copy.
- Training checkpoint inventory and TensorBoard logs.
- Daily evaluation CSVs containing `source_year=2005`, `weather_variant`, `weather_yrdoy`, and actual current-state `rain/srad/tmax/tmin`.
- Scenario episode metrics and action-pair/action-change audit against the original scenario.
- A result JSON and short record stating whether direct-rain observation changes action behavior.

## Decision rule

This is a diagnostic smoke test, not a claim of PPO superiority. Compare task 172 against task 168/170 under the shared six-scenario setup. The primary response signal is weather-variant action change at matched DAPs after DAP1, with legal actions and output provenance verified. Do not start 5K/20K training from this prompt unless the 2K smoke is complete and interpretable.
