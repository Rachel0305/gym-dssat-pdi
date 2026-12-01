# HL/YC selected stability candidates 25K execution（2026-08-14）

## Scope and controls

The selected candidates were run serially in `nifty_taussig` with
`/opt/gym_dssat_pdi/bin/python`. Seed, lowIC inputs, 2004--2013 training years,
2014--2023 validation years, raw/no-forecast observation, 16-action grid,
reward, safety wrapper and native DSSAT automatic irrigation were unchanged.
No 50K/75K/100K training was started. The 2K smoke had already passed for both
selected candidates. Training summaries do not contain ETCP; WP_ET was not
inferred and no five-scenario replay was started.

## HL: `n_epochs=3`

| checkpoint | yield mean kg/ha | irrigation mm | N kg/ha | PFP_N | nonzero pairs | post-DAP1 actions/year | signatures | technical gate |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 5K | 6676.7 | 135.0 | 240.0 | 27.82 | 4 | 8.0 | 1 | pass |
| 10K | 6819.0 | 238.5 | 240.0 | 28.41 | 8 | 9.0 | 2 | pass |
| 25K | 6653.3 | 124.5 | 240.0 | 27.72 | 7 | 4.0 | 4 | pass |

The 10K checkpoint is the best internal HL checkpoint by yield and resource
use, but 25K falls back toward lower irrigation. Relative to the existing HL
25K candidate (6844.3 kg/ha, 225 mm irrigation), this is not a confirmed
performance improvement. A full replay is not yet authorized; if pursued, 10K
must be evaluated as an early-stop candidate rather than treating 25K as the
default.

## YC: `clip_range=0.1`

| checkpoint | yield mean kg/ha | irrigation mm | N kg/ha | PFP_N | nonzero pairs | post-DAP1 actions/year | signatures | technical gate |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 5K | 5643.3 | 30.0 | 240.0 | 23.51 | 1 | 1.0 | 1 | fail |
| 10K | 6398.8 | 73.5 | 240.0 | 26.66 | 2 | 3.9 | 2 | pass |
| 25K | 5754.4 | 33.0 | 240.0 | 23.98 | 2 | 1.1 | 2 | pass |

The candidate is rejected for promotion: collapse appears by 5K and remains
at 25K, with yield far below the existing YC 25K candidate (8201.7 kg/ha,
228 mm irrigation). The technical gate at 25K does not rescue the performance
failure. No WP_ET claim or replay is allowed for this candidate.

## Decision

- HL `n_epochs=3`: not a demonstrated performance improvement. The only
  plausible follow-up is a pre-registered 10K early-stop replay, because 10K
  is better than its own 5K/25K checkpoints.
- YC `clip_range=0.1`: rejected; do not use it as a YC result.
- YC `n_epochs=3`: the isolated 25K fallback completed without OOM and passed
  the technical transmission gate, but did not improve on the existing YC
  25K candidate. Its 10K checkpoint is the only plausible replay candidate;
  25K falls back toward lower irrigation and lower yield. The cross-year
  signature count is one at all three checkpoints, so this is not evidence of
  robust year-adaptive behavior.

## YC: `n_epochs=3` fallback

| checkpoint | yield mean kg/ha | irrigation mm | N kg/ha | PFP_N | nonzero pairs | post-DAP1 actions/year | signatures | technical gate |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 5K | 8191.4 | 219.0 | 160.0 | 51.20 | 3 | 6.3 | 1 | pass |
| 10K | 8197.6 | 214.5 | 240.0 | 34.16 | 5 | 10.3 | 1 | pass |
| 25K | 8107.7 | 147.0 | 240.0 | 33.78 | 3 | 10.2 | 1 | pass |

The 10K checkpoint is close to the existing YC 25K candidate in yield
(8197.6 versus 8201.7 kg/ha) while using less irrigation (214.5 versus 228 mm),
but that comparison is training-validation output only. ETCP and `WP_ET` are
not present in the 25K summary, so no water-productivity claim is allowed
without a native-automatic-irrigation replay.

## Native automatic-irrigation replay of the plausible 10K checkpoints

The HL and YC 10K checkpoints were replayed over 2014--2023 against the same
four non-PPO scenarios. The comparison used native DSSAT automatic irrigation
(`dssat_auto`) and explicitly excluded `dssat_auto_external_n` and all external
nitrogen control.

| site/checkpoint | PPO yield | PPO WP_ET | PPO PFP_N | PPO irrigation | PPO N | yield wins/10 | WP_ET wins/10 | PFP_N wins/10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HL 10K, `n_epochs=3` | 6819.1 | 1.46 | 28.43 | 238.5 | 240.0 | 6 | 1 | 4 |
| YC 10K, `n_epochs=3` | 8197.6 | 2.24 | 34.15 | 214.5 | 240.0 | 2 | 0 | 10 |

HL therefore has a usable but metric-dependent 10K checkpoint; it is not a
uniform advantage. YC 10K has a strong nitrogen-productivity result and nearly
matches the best yield, but it does not win `WP_ET` and should not be described
as universally superior. Neither site is approved for a new 50K/75K/100K run
from this sweep.

## Artifacts

- HL config/prompt/runner: `configs/078_01_hla_lowIC_nepochs3_25k.json`,
  `prompts/078_01_hl_lowIC_nepochs3_25k.md`,
  `src/run_078_079_hl_yc_selected_25k.py`.
- YC config/prompt/runner: `configs/079_01_yca_lowIC_clip010_25k.json`,
  `prompts/079_01_yc_lowIC_clip010_25k.md`,
  `src/run_078_079_hl_yc_selected_25k.py`.
- YC fallback config/prompt: `configs/079_02_yca_lowIC_nepochs3_25k.json`,
  `prompts/079_02_yc_lowIC_nepochs3_25k.md`.
- HL output: `benchmark_results/078_01_hla_lowIC_nepochs3_25k/`.
- YC output: `benchmark_results/079_01_yca_lowIC_clip010_25k/`.
- YC fallback output: `benchmark_results/079_02_yca_lowIC_nepochs3_25k/`.
- HL native-auto replay prompt/config/output: `prompts/080_hl_lowIC_nepochs3_10k_native_auto_replay.md`,
  `configs/080_hla_lowIC_nepochs3_10k_native_auto_replay.json`,
  `benchmark_results/080_00_hla_lowIC_nepochs3_10k_native_auto_replay/`.
- YC native-auto replay prompt/config/output: `prompts/081_yc_lowIC_nepochs3_10k_native_auto_replay.md`,
  `configs/081_yca_lowIC_nepochs3_10k_native_auto_replay.json`,
  `benchmark_results/081_00_yca_lowIC_nepochs3_10k_native_auto_replay/`.
- Isolated replay runner: `src/run_080_081_hl_yc_native_auto_replay.py`.

The subsequent corrected independent-seed smoke is documented in
`docs/2026-08-14_hl_yc_nepochs3_seed1_validation_execution.md`. The earlier
082--084 outputs are retained only as seed-propagation audit records, not as
valid seed-1 evidence.
