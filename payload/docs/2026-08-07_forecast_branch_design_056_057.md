# 2026-08-07 forecast branch design for SYA and LCA

## Why not simply append raw future weather?

Earlier SYA weather-forecast branches showed that directly appending raw weather values can increase the observation dimension without producing a robust weather-responsive policy. Some checkpoints looked acceptable at endpoint level, but the action sequences were template-like or collapsed. Therefore, 056/057 do not repeat the raw-feature design.

## Literature-grounded design choice

The crop-model + weather-forecast literature most commonly uses weather forecasts through predictive control logic: short-term forecasts are used to anticipate rainfall, heat, soil-water deficit, and sometimes nutrient-loss risk. The useful signal is usually a compressed future risk or an objective evaluated over a future horizon, not a long raw weather vector.

For training cost and file-I/O safety, 056/057 implement a lightweight forecast-informed RL branch rather than nested daily DSSAT rollouts. The implemented branch appends normalized engineered summaries of future weather:

- next 3/7/14-day rainfall;
- past 7-day rainfall;
- next 7-day temperature and heat-day summaries;
- next 7-day solar radiation;
- heavy-rain, dry-spell, and N-leaching-risk flags.

The future windows exclude the current date. This is audited in `forecast_calendar_audit.csv`.

## Experimental contract

056 and 057 keep everything except the observation information structure unchanged:

- same station/input profile as accepted baseline;
- same train/validation years;
- same PPO seed and 100K training budget;
- same action grid;
- same reward and safety wrappers.

The selected forecast checkpoint must be non-inferior to the current accepted no-forecast PPO in yield, WP_ET, and PFP_N. If this fails, the forecast branch is archived as a negative ablation and is not promoted to the manuscript's main result.

## If a stronger forecast method is needed later

The stronger but much more expensive option is a model-predictive-control style branch: at each decision day, inject weather forecast scenarios into DSSAT or a surrogate model and estimate future soil water, nitrogen stress, and leaching risk under candidate actions. This is closer to MPC, but it would multiply DSSAT runs inside PPO training and may cause severe I/O and memory pressure. It should only be attempted after the lightweight engineered branch is tested.
