# YC PPO Slide 1 visual assets audit

## Status

- `YC_PPO_SLIDE1_VISUAL_ASSETS_READY`
- Python/matplotlib only; no training, validation rerun, DSSAT rerun, PPO/DSSAT logic change, or PPTX generation was performed.
- All scientific values in the figures and cards were read from the four 028_01 CSV inputs.

## Output paths

1. Main trajectory: `figures/slide1_ppo_6run_checkpoint_trajectory.png` and `figures/slide1_ppo_6run_checkpoint_trajectory.svg`
2. Key-number cards: `figures/slide1_ppo_key_numbers.png` and `figures/slide1_ppo_key_numbers.svg`
3. Best-vs-final backup: `figures/slide1_ppo_best_vs_final.png` and `figures/slide1_ppo_best_vs_final.svg`
4. 16:9 layout mockup: `figures/slide1_layout_mockup.png`

## Main trajectory values

Descriptive display threshold: `8,000 kg/ha` (read from key-number notes).

| run_label    |   25K yield (kg/ha) |   50K yield (kg/ha) |   75K yield (kg/ha) |   100K yield (kg/ha) |
|:-------------|--------------------:|--------------------:|--------------------:|---------------------:|
| Original_s0  |            8201.599 |            6825.946 |            6140.797 |             6072.489 |
| Original_s1  |            8202.213 |            8203.169 |            8202.778 |             5348.288 |
| Original_s2  |            8202.367 |            8202.400 |            8200.792 |             8200.792 |
| Augmented_s0 |            8202.935 |            8144.446 |            8202.060 |             8199.736 |
| Augmented_s1 |            6916.204 |            6822.668 |            6823.598 |             6024.601 |
| Augmented_s2 |            8073.554 |            8202.951 |            6911.501 |             7004.626 |

## Expert baseline

- Mean yield: `8,200.555 kg/ha`
- Mean irrigation: `211.000 mm`
- Mean N: `245.000 kg/ha`
- Source: `benchmark_results/055_02_yca_lowIC_four_baselines_static_level1/evaluation/055_02_baseline_summary.csv`; the formal Expert value was read from the 028_01 key-number CSV, not hand-filled.

## Recommended Slide 1 combination

Use the 16:9 layout mockup as the composition guide: the main six-run trajectory as the hero panel on the left, the 2×2 key-number cards on the right, and the dynamic retention takeaway at the bottom. Keep the best-vs-final figure as the backup diagnostic visual.

## Data conflict check

- Conflict found: **NO**.
- The input trajectory, run-summary, key-number, and best-vs-final CSVs are internally consistent; all six trajectories contain 25K/50K/75K/100K and report `PASS` for 2014–2023.
- No source CSV was modified.

## Reproducibility note

The rendering helper is `src/prepare_yc_ppo_slide1_visual_assets_028_02.py`. PNG exports use 300 dpi except the 16:9 mockup, which uses 192 dpi; SVG text remains editable via matplotlib's `svg.fonttype=none` setting.

YC_PPO_SLIDE1_VISUAL_ASSETS_READY
