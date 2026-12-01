# YC PPO Original seed1 RNG2 KL-GUARD rescue

本报告真实记录 prompt 023：在已知会 collapse 的 RNG2 CONTROL continuation 上，只加入已验证的 KL-based update early stop，测试是否能够 rescue 该轨迹。

## Scope and contract

- CONTROL 直接复用既有 RNG2 结果，未重跑；KL-GUARD 从同一个原始 75K checkpoint 重新开始，continuation RNG=2。
- Starting checkpoint: `benchmark_results/222YCA_O1_yc_v1_original_seed1/models/YCA/YCA_half_split_stress_aware_maskableppo_seed1_ckpt75000.zip`; SHA256 `136180f604b58bcfe612909948db516c4aa00733041653f8b168542fc47f0141`; `num_timesteps=75000`.
- Configured `target_kl=6.666666667e-05`; source semantics are `approx_kl > 1.5 * target_kl`; effective threshold verified as `1.0e-04` by `results/yc_ppo_s1_kl_guard_logic_test.csv`.
- 唯一科学差异是 KL guard；learning rate、clip、entropy、n_steps、batch size、n_epochs 上限、gamma、GAE、network、reward、observation、action space、mask、灌溉/施肥约束、训练年份、IC、cultivar、augmentation 均未修改。
- Formal PPO/DQN/DSSAT source code was not modified. RNG0 remains infrastructure-censored and is not involved in this rescue test.

## Training and guard operation

- Training manifest: `benchmark_results/023_yc_ppo_seed1_rng2_kl_guard_rescue/klguard_rng2/completion_manifest.json`; final steps `100056`.
- Training metrics: `results/yc_ppo_s1_rng2_klguard_training_metrics.csv`; required guard fields were extracted from the actual TensorBoard event file.
- Guard trigger rate `0.6647`; mean attempted/completed epochs `5.0000`/`4.2428`; mean optimizer steps `3.5780`; updates with optimizer step `1.0000`.
- Guard not frozen: **TRUE**; the result has actual optimizer updates and is not maintained by stopping nearly every update at zero work.

## CONTROL vs KL-GUARD validation

- Validation: `results/yc_ppo_s1_rng2_klguard_checkpoint_validation.csv`; deterministic masked 2014–2023, checkpoints 75K/80K/85K/90K/95K/100K.
- CONTROL reference: `results/yc_ppo_s1_control_rng2_checkpoint_validation.csv`; not rerun.

| checkpoint | CONTROL yield | KL-GUARD yield | Δ yield | CONTROL I | KL-GUARD I | CONTROL N | KL-GUARD N |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 75000 | 8202.778 | 8202.778 | 0.000 | 214.500 | 214.500 | 240.000 | 240.000 |
| 80000 | 8202.972 | 8202.792 | -0.180 | 214.500 | 214.500 | 240.000 | 240.000 |
| 85000 | 8202.759 | 8202.725 | -0.034 | 211.500 | 214.500 | 240.000 | 240.000 |
| 90000 | 8203.224 | 8192.620 | -10.603 | 193.500 | 189.000 | 240.000 | 184.000 |
| 95000 | 8202.241 | 8117.060 | -85.181 | 178.500 | 189.000 | 240.000 | 148.000 |
| 100000 | 5348.288 | 7472.490 | 2124.202 | 45.000 | 177.000 | 40.000 | 116.000 |

- CONTROL 100K mean yield: `5348.288` kg/ha; KL-GUARD 100K: `7472.490` kg/ha; improvement `2124.202` kg/ha.
- KL-GUARD own-best pre-100K checkpoint: `80000`; drop to 100K `730.302` kg/ha.
- I/N management: at 100K CONTROL mean I/N `45.000`/`40.000`; KL-GUARD `177.000`/`116.000`. No constraint was changed.
- Comparison CSV: `results/yc_ppo_s1_rng2_control_vs_klguard.csv`.

## Late-window update comparison

- `85-90K`: CONTROL approx_kl median/mean `0.00012239`/`0.00025847`; KL-GUARD `0.00013869`/`0.00017317`; KL-GUARD clip median `0.00000000`; trigger rate `0.7429`; completed epochs `4.0286`.
- `90-95K`: CONTROL approx_kl median/mean `0.00017191`/`0.00039563`; KL-GUARD `0.00015498`/`0.00020215`; KL-GUARD clip median `0.00000000`; trigger rate `0.8235`; completed epochs `3.9706`.
- `95-100K`: CONTROL approx_kl median/mean `0.00043120`/`0.00054973`; KL-GUARD `0.00014041`/`0.00024206`; KL-GUARD clip median `0.00000000`; trigger rate `0.8000`; completed epochs `3.8286`.
- Late summary CSV: `results/yc_ppo_s1_rng2_control_vs_klguard_late_update_summary.csv`.
- These are descriptive logged comparisons only; they do not establish that KL causally caused the CONTROL collapse or that the guard universally solves collapse.

## Transient disturbance check

RNG2 checkpoint-level yield/I/N rows are retained in the validation CSV. Any intermediate movement is described by the 80K–95K rows and later 100K row; no new threshold or classification was introduced.

## RNG0 handling

RNG0 remains a DSSAT native infrastructure-censored trajectory, not PPO collapse; it is not replaced, repaired, rerun, or included in this rescue test.

## Required answers

1. RNG2 KL-GUARD complete to 100K? **YES**.
2. Effective KL threshold still 1e-4? **YES** (`1.0e-04`).
3. Guard triggered without freezing? **YES**; trigger rate `0.6647`, optimizer-step fraction `1.0000`.
4. 95–100K update instability reduced? **TRUE** by the recorded median approx_kl comparison; descriptive only.
5. KL-GUARD 100K yield: **7472.490 kg/ha**.
6. Improvement over CONTROL 5348.288: **2124.202 kg/ha**.
7. I/N management intensity preserved? **Contract level: YES; observed policy-use level: NO / changed**. The I/N constraints were unchanged, but at 100K the observed means changed from CONTROL `I=45.000, N=40.000` to KL-GUARD `I=177.000, N=116.000`; this is a policy-behavior difference, not a contract modification.
8. Final decision: **RNG2_KL_GUARD_PARTIAL_RESCUE**.

No other RNG KL-GUARD, RNG6+, threshold sweep, entropy/clip/lr change, seed expansion, augmentation, or site expansion was run.

YC_PPO_SEED1_RNG2_KL_GUARD_RESCUE_COMPLETE
