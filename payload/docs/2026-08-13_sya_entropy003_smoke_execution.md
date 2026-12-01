# SYA seed3 entropy-coefficient 0.03 smoke execution

## Scope

This was a single-factor diagnostic of the late policy-template problem. The
canonical SYA seed3 contract was restored: 7-day minimum gaps, originIC, raw
032_22 observations, no weather forecast, the 16-action grid, canonical reward,
same train/validation years, seed 3, and the canonical PPO configuration. Only
`ent_coef` changed from `0.01` to `0.03`.

The run used a fresh `080` output root in `nifty_taussig` with
`/opt/gym_dssat_pdi/bin/python`, one process, and no modification of 076/078/079.

## Result

Dry-run passed and the loaded model confirmed `ent_coef=0.03` with all other
PPO kwargs unchanged. The 2K smoke completed in about 84 seconds without OOM.

Both 1K and 2K passed the corrected mechanism gate:

| checkpoint | nonzero pairs | post-DAP1 years | legacy pair signatures | DAP-aware full signatures | mask-valid=1 fraction |
|---:|---:|---:|---:|---:|---:|
| 1K | 5 | 10/10 | 2 | 10 | 82.1% |
| 2K | 5 | 10/10 | 2 | 10 | 75.3% |

All daily/required fields were complete and off-grid, requested-to-safe,
raw-to-safe, and safe-to-DSSAT mismatch counts were zero. No WP_ET, yield-win,
or five-scenario claim is inferred from this smoke.

## Interpretation and next gate

Compared with the canonical seed3 2K smoke and the gap=3 intervention, the
larger entropy coefficient produces more cross-year DAP-aware action diversity
and fewer one-valid-action rows. This supports insufficient late exploration as
a plausible contributor, but a 2K smoke is not evidence of long-run stability.

The candidate is eligible for one isolated 25K checkpoint validation with
`ent_coef=0.03`. Do not combine this with mask, reward, observation, network,
learning-rate, seed, or forecast changes. The 25K run must stop if its DAP-aware
signature count collapses to one or any transmission gate fails; no automatic
50K/100K continuation or replay is authorized by this smoke.

## Artifacts

- Prompt: `prompts/2026-08-13_sya_entropy003_smoke2k.md`
- Config: `configs/080_sya_entropy003_smoke2k.json`
- Runner: `src/run_080_sya_entropy003_smoke2k.py`
- Effective YAML: `configs/080_sya_entropy003_effective.yaml`
- Result: `benchmark_results/080_00_sya_entropy003_smoke2k/080_smoke_result.json`
