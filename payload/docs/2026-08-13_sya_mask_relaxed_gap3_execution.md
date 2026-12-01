# SYA mask-relaxed gap-3 experiment execution

## Scope

This is a single-factor diagnostic of the late policy-template problem observed
in SY seed3. The baseline is the canonical `076` contract; only the minimum
days between irrigation/fertilization actions changed from 7 to 3. The action
grid, season limits, daily caps, DAP windows, reward, raw observation contract,
weather setting, seed, PPO kwargs, input root, and train/validation years were
kept fixed.

No existing result was overwritten. The run used a fresh `078` output root in
`nifty_taussig` with `/opt/gym_dssat_pdi/bin/python` and one process.

## Dry-run and smoke result

Dry-run passed with no issues. The effective loaded PPO kwargs were exactly the
canonical values: learning rate `3e-4`, gamma/GAE `1`, n_steps/batch `144`, five
epochs, entropy coefficient `0.01`, clip `0.2`, and `[64,64]` policy/value
networks.

The 2K smoke completed in about 80 seconds without OOM. Both 1K and 2K had:

- 10/10 validation daily files and required fields;
- off-grid, requested-to-safe, raw-to-safe, and safe-to-DSSAT mismatches all 0;
- 4 nonzero action pairs and actions after DAP1 in all 10 years;
- two distinct legacy pair-set signatures and two distinct DAP-aware complete
  event signatures;
- `mechanism_pass=true` under the corrected smoke rule.

The fraction of daily rows with only one valid masked action was still high:
approximately 94.2% at 1K and 91.7% at 2K. Therefore the intervention did not
remove the structural mask bottleneck; it only produced a minimal measurable
cross-year difference in this short smoke.

No WP_ET or five-scenario performance claim is inferred from this smoke.

## Decision

The 2K mechanism gate passes, so the candidate is eligible for a separately
isolated 25K checkpoint test. This document does **not** authorize 50K/75K/100K
or a five-scenario replay. Those require a new long-run output root and the same
corrected DAP-aware gate. If the 25K run returns to one complete event signature
or leaves the transmission gate, stop without escalating.

## Artifacts

- Prompt: `prompts/2026-08-13_sya_mask_relaxed_gap3_smoke2k.md`
- Config: `configs/078_sya_mask_relaxed_gap3_smoke2k.json`
- Runner: `src/run_078_sya_mask_relaxed_gap3_smoke2k.py`
- Effective YAML: `configs/078_sya_mask_relaxed_gap3_effective.yaml`
- Result: `benchmark_results/078_00_sya_mask_relaxed_gap3_smoke2k/078_smoke_result.json`
- 2K audit: `benchmark_results/078_00_sya_mask_relaxed_gap3_smoke2k/audits/078_ckpt2000_action_audit.csv`
