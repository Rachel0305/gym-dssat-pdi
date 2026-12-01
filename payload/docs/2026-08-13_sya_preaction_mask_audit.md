# SYA action-selection-time mask audit

## Purpose

The daily CSV records `mask_valid_action_count` after the environment step. To
exclude a timing artifact, this audit reconstructs the legal action count before
each action using the previous cumulative irrigation/N, previous positive-action
DAP, the 16-action grid, and the canonical safety rules.

This is read-only; no PPO model was loaded and no DSSAT run was started.

## Results

| run/checkpoint | pre-action mask=1 fraction | pre-action mean legal actions | post-export mask=1 fraction |
|---|---:|---:|---:|
| canonical seed3 25K | 95.7% | 1.38 | 96.4% |
| canonical seed3 100K | 94.9% | 1.30 | 95.7% |
| entropy=0.03 2K | 74.6% | 2.00 | 75.3% |
| entropy=0.03 25K | 94.9% | 1.22 | 96.4% |
| gap=3 2K | 89.6% | 1.53 | 91.7% |
| gap=3 25K | 95.7% | 1.40 | 97.1% |

The pre-action and exported post-action measures are close, so the 25K collapse
is not caused by logging the mask one step late. Both the entropy intervention
and the gap intervention improve early 2K diversity, then return to a severely
contracted feasible space by 25K.

## Mechanistic interpretation

The 081/25K deterministic trajectory uses the same events in every validation
year:

`DAP1 I45/N0 → DAP2 I0/N120 → DAP8 I0/N120 → DAP9 I45/N0 → DAP16 I45/N0 → DAP23 I15/N0`.

That consumes approximately `I=150 mm` and `N=240 kg/ha`. The season soft limits
are `I=160` and `N=250`, while the smallest positive grid increments are `15 mm`
and `40 kg/ha`. After this template has been selected, only `10 mm` irrigation
and `10 kg/ha` nitrogen remain—less than either positive increment—so later
positive actions are mechanically impossible. A fixed early template therefore
creates its own no-op tail and reinforces the appearance of collapse.

The audit does not by itself prove why the early events are identical across
years. The leading hypotheses are that early-season state differences are not
being converted into sufficiently different deterministic logits, and that the
delayed terminal-yield signal plus immediate resource costs make this budget-
filling template an easy stable local solution. The evidence does not support
an input/DSSAT transmission failure.

## Consequence for experiments

Increasing entropy alone is not enough: it changes early exploration but does
not prevent a later budget lock-in. Relaxing the minimum gap alone is also not
enough because the season budget and action quanta still force the tail after
the same early choices.

The next informative experiment should keep reward, PPO, seed, observation, and
input fixed while testing a pre-action mask design that avoids irreversible
budget lock-in (for example, reserve-aware legality or a no-op/positive-action
feasibility audit). It must first pass a 2K smoke and explicitly report
pre-action mask counts; no long training should start without that gate.

## Artifact

- Script: `src/audit_082_sya_preaction_mask_counts.py`
- Detail: `benchmark_results/082_00_sya_preaction_mask_audit/sya_preaction_mask_detail.csv`
- Summary: `benchmark_results/082_00_sya_preaction_mask_audit/sya_preaction_mask_summary.csv`
- JSON: `benchmark_results/082_00_sya_preaction_mask_audit/sya_preaction_mask_audit.json`
