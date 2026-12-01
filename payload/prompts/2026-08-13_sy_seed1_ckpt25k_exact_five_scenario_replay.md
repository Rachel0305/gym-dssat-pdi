# 073 SY seed1 checkpoint-25K exact five-scenario replay

## Objective

Replay the SY seed1 25K checkpoint for the ten validation years and combine it
with the already frozen four baseline snapshots for the five-scenario metrics.

## Non-negotiable contract

- Run only inside `nifty_taussig` with `/opt/gym_dssat_pdi/bin/python`.
- Use the exact `run_five_site_half_split_stress_aware_maskableppo_batch_032_22`
  configuration and `base.make_env` contract used by the 070 direct evaluator.
- Use the originIC inputs, raw observations, no weather forecast, and the 16
  action grid `[0,15,30,45] x [0,40,80,120]`.
- Do not import or patch the 042_10/040_36 lowIC wrapper.
- Do not train, alter frozen baselines, or write into any prior output root.
- Stop immediately if any PPO endpoint differs from the saved 070 validation
  endpoint by more than 0.5 kg/ha.

## Output

Write isolated snapshots, daily CSV, five-scenario metric CSV/JSON, manifests,
and this prompt under `benchmark_results/073_00_sya_seed1_ckpt25k_exact_five_scenario_replay`.
No figure is required in this gate; figures are generated only after metrics
and provenance pass.
