# SYA seed3 reserve-aware mask 2K execution

## Scope

This is a single-factor mask experiment addressing early seasonal-budget lock-in.
The canonical SYA seed3 contract was kept: originIC, raw 032_22 observations,
no forecast, seed 3, 16 actions, canonical PPO kwargs, canonical reward,
canonical 7-day gaps, daily caps, DAP windows, season limits, input root, and
train/validation years. Only action legality changed.

The reserve-aware rule preserves one smallest positive irrigation increment
(`15 mm`) and one smallest positive nitrogen increment (`40 kg/ha`) in the
remaining budget until each management window closes; the reserve is released
on the last allowed DAP. A fresh 083 output root was used in `nifty_taussig` with
one process. No old result was overwritten.

## 2K smoke result

Dry-run passed. Loaded PPO kwargs were canonical (`ent_coef=0.01`, lr `3e-4`,
gamma/GAE `1`, n_steps/batch `144`, five epochs, clip `0.2`, networks
`[64,64]`). The smoke completed in about 80 seconds without OOM.

| checkpoint | nonzero pairs | post-DAP1 years | legacy pair signatures | DAP-aware full signatures | exported mask=1 fraction |
|---:|---:|---:|---:|---:|---:|
| 1K | 3 | 10/10 | 1 | 7 | 56.6% |
| 2K | 3 | 10/10 | 1 | 10 | 33.8% |

At both checkpoints all daily/required fields were complete, and off-grid,
requested-to-safe, raw-to-safe, and safe-to-DSSAT mismatch counts were zero.
The corrected mechanism gate passed at both checkpoints. The 2K result is a
substantial short-run improvement over the canonical and entropy-only runs,
which had approximately 95% and 75% mask=1 rows respectively at their tested
2K/25K stages.

No WP_ET, yield-win, or five-scenario claim is inferred from this smoke.

## Decision

The candidate is eligible for one isolated 25K checkpoint validation with the
same reserve-aware rule. The 25K run must stop if the DAP-aware signature count
returns to one or any transmission gate fails. No automatic 50K/75K/100K
continuation or replay is authorized by this smoke.

## Artifacts

- Prompt: `prompts/2026-08-13_sya_reserve_aware_mask_smoke2k.md`
- Config: `configs/083_sya_reserve_aware_mask_smoke2k.json`
- Runner: `src/run_083_sya_reserve_aware_mask_smoke2k.py`
- Effective YAML: `configs/083_sya_reserve_aware_effective.yaml`
- Result: `benchmark_results/083_00_sya_reserve_aware_mask_smoke2k/083_smoke_result.json`
