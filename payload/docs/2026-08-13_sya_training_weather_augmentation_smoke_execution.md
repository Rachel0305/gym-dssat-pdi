# SYA training-weather augmentation 2K execution

## Scope

085 tested temporally smooth weather-domain randomization during training only.
The canonical SYA seed3 contract remained fixed: originIC, raw 032_22
observations, no forecast, canonical action grid/mask/reward, canonical PPO
kwargs, input root, and split years. Validation environments used the original
weather. Source `.WTH` files were not modified.

The training perturbation was one deterministic realization per training year:
rain factors by 7-day block in `[0.7,1.3]`, common tmax/tmin offsets by 14-day
block in `[-2,2] C`, and radiation factors by 14-day block in `[0.9,1.1]`.

## 2K result

Dry-run passed. The smoke completed in about 80 seconds without OOM. The
augmentation manifest records eight training-year rendered weather files, each
with a source hash and a different rendered hash; source hash checks match the
original SY weather files.

| checkpoint | nonzero pairs | post-DAP1 years | legacy pair signatures | DAP-aware full signatures | mask=1 fraction |
|---:|---:|---:|---:|---:|---:|
| 1K | 3 | 10/10 | 1 | 1 | 96.4% |
| 2K | 3 | 10/10 | 2 | 2 | 96.3% |

All daily/required fields were complete, and off-grid, requested-to-safe,
raw-to-safe, and safe-to-DSSAT mismatch counts were zero. The 2K corrected
mechanism gate technically passed, but the action diversity improvement was
minimal and far weaker than the reserve-mask smoke. No WP_ET, yield-win, or
five-scenario claim is inferred.

## Decision

Training-weather augmentation is not a compelling next candidate from this
smoke: it did not materially reduce the mask bottleneck or produce robust
cross-year action diversity. Do not promote it to 25K without an explicit new
authorization. If pursued later, the augmentation should be treated as a
robustness/sensitivity branch, not a replacement for canonical training.

## Artifacts

- Prompt: `prompts/2026-08-13_sya_training_weather_augmentation_smoke2k.md`
- Config: `configs/085_sya_training_weather_augmentation_smoke2k.json`
- Runner: `src/run_085_sya_training_weather_augmentation_smoke2k.py`
- Effective YAML: `configs/085_sya_training_weather_augmentation_effective.yaml`
- Result: `benchmark_results/085_00_sya_training_weather_augmentation_smoke2k/085_smoke_result.json`
- Weather manifest: `benchmark_results/085_00_sya_training_weather_augmentation_smoke2k/evaluation/085_weather_augmentation_manifest.json`
