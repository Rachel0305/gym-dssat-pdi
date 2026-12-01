# SYA seed3 entropy coefficient 0.03 25K execution

## Scope and provenance

This was the authorized follow-up to the passing 080 2K smoke. It used a fresh
081 output root in `nifty_taussig` with `/opt/gym_dssat_pdi/bin/python`, one
process, seed 3, SYA originIC, raw 032_22 observations, no forecast, canonical
7-day action mask, canonical 16-action grid, reward, DSSAT input root,
train/validation years, and all PPO kwargs unchanged except `ent_coef=0.03`.

No existing result was overwritten. No 50K/75K/100K training or five-scenario
replay was started.

## Dry-run and 25K result

Dry-run passed. The loaded model confirmed the intended kwargs: learning rate
`3e-4`, gamma/GAE `1`, n_steps/batch `144`, five epochs, entropy coefficient
`0.03`, clip `0.2`, and policy/value networks `[64,64]`.

The 25K run completed in about 173 seconds without OOM. All ten daily files and
required fields were complete, and all four transmission mismatch counts were
zero. There were three nonzero action pairs and post-DAP1 actions in all ten
years. However:

- legacy pair-set signature count: `1`;
- DAP-aware complete event signature count: `1`;
- complete event trajectory collapse: `true`;
- daily rows with exactly one valid masked action: `96.4%`.

The corrected 25K mechanism gate therefore failed. The 080 2K improvement did
not persist during longer training, so the entropy increase alone is
insufficient to establish long-run stability.

## Decision

The 081 candidate is **not** eligible for 50K/75K/100K continuation or replay.
The evidence now indicates that entropy coefficient affects early exploration,
but the late fixed-template behavior is also driven by the action-mask/state or
reward-credit structure. Any further experiment must be a new single-factor
2K diagnostic; do not combine entropy, mask, reward, observation, network,
learning-rate, seed, or forecast changes.

WP_ET and yield-win claims are not inferred because the corrected mechanism gate
failed and no five-scenario replay was run.

## Artifacts

- Prompt: `prompts/2026-08-13_sya_entropy003_25k.md`
- Config: `configs/081_sya_entropy003_25k.json`
- Runner: `src/run_081_sya_entropy003_25k.py`
- Effective YAML: `configs/081_sya_entropy003_effective.yaml`
- Result: `benchmark_results/081_00_sya_entropy003_25k/081_formal_result.json`
- Audit: `benchmark_results/081_00_sya_entropy003_25k/audits/081_ckpt25000_action_audit.csv`
