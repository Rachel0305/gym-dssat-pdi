# SYA seed3 reserve-aware mask 25K execution

## Scope and provenance

084 followed the passing 083 2K smoke. It used a fresh output root in
`nifty_taussig` with `/opt/gym_dssat_pdi/bin/python`, one process, seed 3, SYA
originIC, raw 032_22 observations, no forecast, canonical 16-action grid,
canonical PPO kwargs, reward, 7-day gaps, daily caps, DAP windows, season
limits, input root, and train/validation years. The only intervention was the
reserve-aware legality rule: preserve `15 mm` irrigation and `40 kg/ha` N until
the corresponding management window closes.

No existing result was overwritten. No 50K/75K/100K training or replay ran.

## 25K result

Dry-run passed and loaded PPO kwargs were canonical (`ent_coef=0.01`, lr
`3e-4`, gamma/GAE `1`, n_steps/batch `144`, five epochs, clip `0.2`,
`[64,64]` networks). Training completed in about 174 seconds without OOM.

All ten daily files and required fields were complete. Off-grid,
requested-to-safe, raw-to-safe, and safe-to-DSSAT mismatch counts were all
zero. However, the behavior gate failed:

- unique nonzero action pairs: `1`;
- post-DAP1 action years: `0/10`;
- legacy pair-set signatures: `1`;
- DAP-aware complete event signatures: `1`;
- every validation year selected only `DAP1 I45/N120`, then no-op;
- exported mask=1 fraction: `18.2%`;
- reconstructed pre-action mask=1 fraction: `17.5%`, mean legal actions `10.8`.

The last two figures are important: unlike the canonical/entropy-only 25K
runs, the reserve-aware 25K policy still had many legal actions available after
the first intervention. Thus this failure is **not** evidence that the reserve
mask mechanically blocked all later actions. Instead, under the unchanged
resource-cost/terminal-yield reward, the learned deterministic policy adopted a
single early high-cost action and then a no-op template. The reserve intervention
changed the feasible trajectory enough to alter the local optimum, but did not
produce robust weather-adaptive behavior.

## Decision

084 is **not** eligible for 50K/75K/100K continuation or five-scenario replay.
The 083 2K improvement was an early-smoke effect and did not persist to 25K.
Do not combine reserve, entropy, reward, observation, network, learning-rate,
seed, or forecast changes in the next experiment.

WP_ET, yield, and cross-seed claims are not inferred because the corrected
mechanism gate failed.

## Artifacts

- Prompt: `prompts/2026-08-13_sya_reserve_aware_mask_25k.md`
- Config: `configs/084_sya_reserve_aware_mask_25k.json`
- Runner: `src/run_084_sya_reserve_aware_mask_25k.py`
- Effective YAML: `configs/084_sya_reserve_aware_effective.yaml`
- Result: `benchmark_results/084_00_sya_reserve_aware_mask_25k/084_formal_result.json`
- Audit: `benchmark_results/084_00_sya_reserve_aware_mask_25k/audits/084_ckpt25000_action_audit.csv`
