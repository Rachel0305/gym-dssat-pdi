# FQ weather identity repair 116

115 stopped in the FQ technical smoke, before any formal FQ seed. HL, LC and YC have 24 completed seeds and remain referenced unchanged.

The isolated reproduction `results/fq_weather_diagnostic_116/mismatch.json` records action date 2006-07-07 (2006188). Previous-day driver radiation is 0.0 while the raw DSSAT state is 0.10000000149011612. Rain, Tmax and Tmin match the previous day. This is an observed radiation transformation, not evidence of a one-day calendar offset. The original exception occurred while augmenting the observation after logged training step 883; training_progress.json was last persisted at rollout boundary 864.

The new FQ-only resolver accepts SRAD=0 in the driver as SRAD=0.1 in the raw state. Every other weather field and nonzero radiation retains the 1e-4 identity check; nonfinite values fail. Calendar identity and forecast window are unchanged. Original WTH, raw observation, reward, PPO, action grid and forecast features are unchanged. Only the validation expectation is transformed. No blanket tolerance increase or date fallback is introduced.

Original 115 files and failed outputs remain untouched. New runner/config/manager/monitor use version 116. Resolver positive, four negative-weather cases and NaN rejection passed in `results/fq_weather_diagnostic_116/resolver_tests.json`. The 2K smoke and its evaluations must pass before formal FQ scheduling. Prefix trajectory comparison is required before production.

The new manager reuses all 24 completed seeds from their original roots, then serially runs FQ seeds 0-7. Runtime memory policy 108 and cooperative thread guard 115 remain in effect. No startup host-RAM threshold is reintroduced.

Validation completed: 2016 training steps, 14 optimization rows ending n_updates=70, three smoke evaluations and protected-files check passed. Original 883 trajectory rows and six optimization rows match exactly. Formal FQ-only serial queue 116 launched after this gate.
