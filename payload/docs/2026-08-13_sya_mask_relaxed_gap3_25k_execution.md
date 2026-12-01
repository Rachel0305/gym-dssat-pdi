# SYA mask-relaxed gap-3 25K execution

## Scope and provenance

This was the authorized follow-up to the passing 078 2K smoke. It used a fresh
079 output root in `nifty_taussig` with `/opt/gym_dssat_pdi/bin/python`, one
process, seed 3, SYA originIC, raw 032_22 observations, no forecast, the same
16-action grid, PPO kwargs, reward, DSSAT input root, train years, and validation
years as the canonical 076 run. The only intervention was retaining the 078
mask change: minimum days between irrigation/fertilization actions set to 3
instead of 7.

No existing result was overwritten. No 50K/75K/100K training and no five-
scenario replay were started.

## Dry-run and 25K result

Dry-run passed. The loaded model confirmed the intended PPO kwargs:
`learning_rate=3e-4`, `gamma=1`, `gae_lambda=1`, `n_steps=batch_size=144`, five
epochs, entropy coefficient `0.01`, clip `0.2`, and policy/value networks
`[64,64]`.

The 25K run completed in about 171 seconds without OOM. Daily files and fields
were complete for all ten validation years, and all four transmission mismatch
counts were zero. There were four nonzero action pairs and post-DAP1 actions in
all ten years. However:

- legacy pair-set signature count: `1`;
- DAP-aware complete event signature count: `1`;
- complete event trajectory collapse: `true`;
- daily rows with exactly one valid masked action: `97.1%`.

Therefore the corrected 25K mechanism gate failed. The short 078 smoke’s two
signatures did not persist to the longer checkpoint; mask relaxation from 7 to
3 days was insufficient to prevent late policy-template formation.

## Decision

The 079 candidate is **not** eligible for 50K/75K/100K continuation or replay.
This is evidence that the late collapse is not explained by the minimum-gap
constraint alone. The next intervention, if authorized, must be a separate
single-factor test (for example entropy coefficient or a more fundamental mask
redesign) with a new 2K smoke. Do not combine it with reward, observation,
network, forecast, or seed changes.

WP_ET and yield-win claims are not inferred because the corrected mechanism gate
failed and no five-scenario replay was run.

## Artifacts

- Prompt: `prompts/2026-08-13_sya_mask_relaxed_gap3_25k.md`
- Config: `configs/079_sya_mask_relaxed_gap3_25k.json`
- Runner: `src/run_079_sya_mask_relaxed_gap3_25k.py`
- Effective YAML: `configs/079_sya_mask_relaxed_gap3_effective.yaml`
- Result: `benchmark_results/079_00_sya_mask_relaxed_gap3_25k/079_formal_result.json`
- Audit: `benchmark_results/079_00_sya_mask_relaxed_gap3_25k/audits/079_ckpt25000_action_audit.csv`
