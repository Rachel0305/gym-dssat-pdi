# HL seed=1, lr=1e-4 25K rescue execution — 2026-08-14

## Scope and provenance

The passed `072_00_hla_lowIC_lr1e4_seed1_maskableppo_smoke2k` model was continued from 2K to 25K total steps with `reset_num_timesteps=false`. The only PPO intervention remained `learning_rate=1e-4`; HL lowIC input, years, seed, raw/no-forecast observation, reward/safety and 16-action grid were unchanged.

Runtime was `nifty_taussig` with `/opt/gym_dssat_pdi/bin/python`, one process. The foreground command timed out at 60 seconds, but the container process continued normally and completed; RSS peaked around 434 MB and no OOM occurred. The run wrote a fresh isolated root:

`benchmark_results/073_00_hla_lowIC_lr1e4_seed1_rescue25k/`

No YC run, 50K/75K/100K run, five-scenario replay, weather forecast, external-N scenario, or frozen artifact modification occurred.

## Results

| checkpoint | nonzero action pairs | post-DAP1 years | coarse cross-year signatures | mechanism gate |
|---:|---:|---:|---:|---|
| 5K | 7 | 10/10 | 4 | pass |
| 10K | 6 | 10/10 | 3 | pass |
| 25K | 5 | 10/10 | 3 | pass |

All checkpoints had 10/10 daily files and required fields. Off-grid, request-to-safe, raw-to-safe and safe-to-DSSAT mismatches were all zero. At 25K, all ten years retained post-DAP1 actions; year-specific action groups included `I30/N0`, `I30/N80`, `I45/N120`, `I45/N40`, with `I0/N40` appearing in some years.

`WP_ET` was not available from the training summary and was not inferred. The result establishes mechanism viability for this seed and intervention, not performance improvement or cross-seed stability. No 50K/75K/100K extension is authorized by this record.
