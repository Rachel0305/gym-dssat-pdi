# HL/YC `n_epochs=3` independent seed-1 validation（2026-08-14）

## Scope

The goal was to test whether the seed-0 `n_epochs=3` early-stop candidate was
stable under an independent seed. Both stations used 2K smoke only: lowIC
inputs, raw/no-forecast observations, the 16-action grid, unchanged reward and
safety wrapper, and native DSSAT automatic irrigation. The strict smoke gate
required complete daily files, zero action-transmission mismatches, at least
two non-zero action pairs, post-DAP1 actions, and at least two cross-year action
signatures.

## Seed-propagation audit

The first 082--084 attempt was not accepted as seed-1 evidence. Its effective
YAML was written with `seed: 1`, but the shared batch module still had a hard
coded `SEED=0`; its inventory and model names therefore recorded seed 0. Those
outputs are preserved as audit-only records and are not used for cross-seed
conclusions.

The isolated runner was corrected to set and restore `batch.SEED` around each
run. The corrected 085/086 inventories, model filenames, and effective YAMLs
all record `seed=1`.

## Corrected results

| site | mean yield kg/ha | irrigation mm | N kg/ha | PFP_N | nonzero pairs | post-DAP1 actions/year | signatures | strict gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| HL, corrected seed 1 | 6802.2 | 240.0 | 240.0 | 28.34 | 4 | 10.2 | 1 | fail |
| YC, corrected seed 1 | 8197.3 | 235.5 | 240.0 | 34.16 | 5 | 9.9 | 1 | fail |

For both stations, daily files, action grid, requested-to-safe, raw-to-safe,
and safe-to-DSSAT transmission checks passed. The failure is specifically the
cross-year signature requirement: each corrected seed-1 policy used one action
signature across all ten validation years. This is treated as late-policy
collapse/insufficient year adaptation, not as a DSSAT or safety-wrapper error.
ETCP/WP_ET were not inferred from the 2K summaries.

## Decision

- Do not start HL or YC 25K/50K/75K/100K from this corrected seed-1 test.
- Do not replace the existing seed-0 paper candidates with these results.
- Keep the seed-0 HL/YC 10K native-auto replay as a conditional secondary
  analysis only; it is not cross-seed validated.
- The main paper remains centered on the already frozen SY and LC results.

## Artifacts

- HL prompt/config/output: `prompts/085_hl_lowIC_nepochs3_seed1_corrected_smoke.md`,
  `configs/085_00_hla_lowIC_nepochs3_seed1_corrected_smoke.json`,
  `benchmark_results/085_00_hla_lowIC_nepochs3_seed1_corrected_smoke_B_nepochs3_smoke2k/`.
- YC prompt/config/output: `prompts/086_yc_lowIC_nepochs3_seed1_corrected_smoke.md`,
  `configs/086_00_yca_lowIC_nepochs3_seed1_corrected_smoke.json`,
  `benchmark_results/086_00_yca_lowIC_nepochs3_seed1_corrected_smoke_B_nepochs3_smoke2k/`.
- Seed-propagation fix: `src/run_078_079_hl_yc_stability_tuning.py` and
  `src/run_078_079_hl_yc_selected_25k.py`.
