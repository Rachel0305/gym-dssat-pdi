# 205HLA HLA weather-augmentation 100K diagnostics record

## Comparison contract

- Old comparator: `054_00_hla_lowIC_expanded_action_maskableppo`.
- New run: `204HLA_hla_lowIC_10y_six_weather_balanced_aug_maskableppo`.
- Both use HLA lowIC, seed 0, the same 16-action grid, reward, action-safety logic, and original 2014–2023 validation years.
- The intended treatment difference is the 2004–2013 training weather bank (10 years x 6 scenarios) plus balanced without-replacement scenario sampling.
- `WP_ET` is read only from exact DSSAT `Summary.OUT`/`ETCP` replay.

## Checkpoint conclusions

- Best augmented yield checkpoint: `10000`.
- Best augmented WP_ET checkpoint: `10000`.
- Best augmented PFP_N checkpoint: `25000`.
- Collapse-trigger checkpoints (one validation action signature): `[10000, 50000, 75000, 100000]`.
- Common checkpoints improving yield, WP_ET and PFP_N together versus 054_00: `[]`.
- Different metrics may favor different checkpoints; all checkpoints remain visible to avoid post-hoc single-metric selection.

## Outputs

- Checkpoint comparison: `benchmark_results/205HLA_hla_weather_aug_100k_diagnostics/tables/205HLA_checkpoint_old_vs_augmented.csv`.
- Training phase process metrics: `benchmark_results/205HLA_hla_weather_aug_100k_diagnostics/tables/205HLA_training_phase_process_metrics.csv`.
- Instability events: `benchmark_results/205HLA_hla_weather_aug_100k_diagnostics/tables/205HLA_training_instability_events.csv`.
- Machine-readable result: `benchmark_results/205HLA_hla_weather_aug_100k_diagnostics/205HLA_result.json`.
