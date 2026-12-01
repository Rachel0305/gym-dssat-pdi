# YC Double-DQN seed2 0–50K GO/NO-GO screen

## Scope and gate

This is the preregistered 016 screen: YC/YCA, seed2, 0–50K environment steps, checkpoints 25K and 50K. The only algorithm delta from the frozen YC DQN contract is `dqn.double_dqn: false -> true`; the 50K budget and two checkpoints are screen controls.

- Config parity: `PASS`; evidence: `results/yc_ddqn_seed2_0_50k_config_parity.csv`.
- Target logic gate: `PASS`; evidence: `results/yc_ddqn_seed2_target_logic_test.csv`.
- Training status: `completed`, seed `2`, environment steps `50000`.

## Held-out validation

Validation uses deterministic masked-greedy policy on 2014–2023 (10 years), with the same 22D raw observation, 16-action table, current mask wrapper, reward, irrigation/fertilizer constraints, and frozen DQN hyperparameters.

| checkpoint | DDQN mean yield (kg/ha) | DDQN mean irrigation (mm) | DDQN mean N (kg/ha) | yield gate | fixed Vanilla yield (kg/ha) | N zero/near-zero |
|---:|---:|---:|---:|:---:|---:|:---:|
| 25K | 8202.758 | 207.000 | 160.000 | PASS | 8203.451 | NO |
| 50K | 4398.874 | 220.500 | 0.000 | FAIL | 4384.488 | YES |

## Decision: NO-GO

GO requires both DDQN 25K mean yield ≥7500 kg/ha and DDQN 50K mean yield ≥7000 kg/ha. Observed decision: **NO-GO**.

If the decision is NO-GO, this screen is closed here; no epsilon, target-sync, replay-buffer, network, Rainbow, dueling, PER, or additional-seed follow-up is proposed by this report.

## Provenance and change boundary

- Formal config: `configs/yc_mask_aware_dqn_formal_227_00.json`; screen runner: `src/run_yc_ddqn_seed2_0_50k_go_nogo_016.py`.
- `observation`: unchanged raw 22D; `reward`: unchanged; `action space`: unchanged 16 actions; `mask logic`: unchanged for collection, greedy selection, replay, and environment; `irrigation/fertilizer constraints`: unchanged; training years: unchanged 2004–2013; validation years: unchanged 2014–2023; IC/input profile: unchanged lowIC; cultivar: unchanged `my_data/MZCER048.CUL`.
- DQN hyperparameters are unchanged: network [256,256,256], learning rate 1e-5, gamma 0.99, batch 1024, replay 100000, learning starts 1024, train frequency 4, gradient steps 1, target sync 120, epsilon 1→0 over 100K, weight decay 0.001, gradient clip 10, Huber loss, uniform replay, CPU. Only the target selection rule changes to Double DQN.
- No formal PPO/DQN source logic was overwritten; no retuning or additional experiment was run.

## Evidence files

- `results/yc_ddqn_seed2_0_50k_config_parity.csv`
- `results/yc_ddqn_seed2_target_logic_test.csv`
- `results/yc_ddqn_seed2_25k_50k_validation.csv`
- `results/yc_ddqn_seed2_vs_vanilla_screen.csv`
- `benchmark_results/016_yc_ddqn_seed2_0_50k/seed_2/training_log.csv` and `benchmark_results/016_yc_ddqn_seed2_0_50k/seed_2/training_log_with_action_gates.csv`
- checkpoints and per-checkpoint provenance under `benchmark_results/016_yc_ddqn_seed2_0_50k/seed_2/checkpoints`

YC_DDQN_SEED2_GO_NOGO_SCREEN_COMPLETE
