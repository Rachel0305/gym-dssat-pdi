# 219YCA YC norm-observation PPO pilot record

## Boundary

- Site: YCA/YC lowIC.
- Data: same 10-year x 6 RAIN-augmented weather bank as 218YCA.
- Action grid unchanged: irrigation [0, 15, 30, 45] mm x N [0, 40, 80, 120] kg/ha.
- Reward unchanged: grain yield - 1.1 x irrigation - 1.58 x N, scaled by 0.001.
- Single learning change: VecNormalize observation normalization; no forecast features.
- Resource fix: release each closed DSSAT environment's own atexit callback.
- 2014-2023 is treated as development validation here, not a pristine final test.

## Why This Change

The diagnosis found very high first-layer saturation and near-zero action response to water/N-only state swaps under fixed masks.
This is evidence for testing observation normalization, not causal proof that normalization alone will solve the policy problem.

```json
{
  "diagnosis_result": "benchmark_results/219YCA_training_regression_diagnosis",
  "218YCA_reward_identity_passed": true,
  "218YCA_matched_saved_actions": true,
  "218YCA_sensitivity": [
    {
      "checkpoint": 5000,
      "intervention": "all_observed_state_same_dap",
      "eligible_rows": 886,
      "changed_action_rows": 88,
      "action_change_rate": 0.09932279909706546,
      "mean_probability_l1": 0.01779639720916748,
      "max_probability_l1": 0.13015440106391907
    },
    {
      "checkpoint": 5000,
      "intervention": "water_n_features_only",
      "eligible_rows": 876,
      "changed_action_rows": 0,
      "action_change_rate": 0.0,
      "mean_probability_l1": 7.453441503457725e-05,
      "max_probability_l1": 0.0017790049314498901
    },
    {
      "checkpoint": 100000,
      "intervention": "all_observed_state_same_dap",
      "eligible_rows": 886,
      "changed_action_rows": 59,
      "action_change_rate": 0.06659142212189616,
      "mean_probability_l1": 0.05023610219359398,
      "max_probability_l1": 0.6364133358001709
    },
    {
      "checkpoint": 100000,
      "intervention": "water_n_features_only",
      "eligible_rows": 876,
      "changed_action_rows": 0,
      "action_change_rate": 0.0,
      "mean_probability_l1": 0.00015937785792630166,
      "max_probability_l1": 0.005353309214115143
    },
    {
      "checkpoint": 200000,
      "intervention": "all_observed_state_same_dap",
      "eligible_rows": 886,
      "changed_action_rows": 0,
      "action_change_rate": 0.0,
      "mean_probability_l1": 0.015301133506000042,
      "max_probability_l1": 0.2804580330848694
    },
    {
      "checkpoint": 200000,
      "intervention": "water_n_features_only",
      "eligible_rows": 876,
      "changed_action_rows": 0,
      "action_change_rate": 0.0,
      "mean_probability_l1": 3.910735176759772e-05,
      "max_probability_l1": 0.0016945339739322662
    }
  ],
  "218YCA_memory": {
    "created": 4,
    "retained_after_normal_close_gc": 4,
    "retained_after_own_atexit_unregister_gc": 0,
    "callbacks": [
      "DssatPdi._cleanup_process",
      "DssatPdi._cleanup_process",
      "DssatPdi._cleanup_process",
      "DssatPdi._cleanup_process"
    ],
    "interpretation": "Controlled reachability test; does not by itself assign all RSS growth to these objects."
  }
}
```

## Checkpoint Summary

| seed | checkpoint_step | validation_years | mean_final_grnwt | mean_simple_profit | mean_WP_ET_kg_m3 | mean_PFP_N | mean_total_irrigation | mean_total_n | mean_irrigation_events | mean_n_events | unique_action_signatures | unique_total_irrigation | unique_total_n | mean_entropy | mean_top_probability | first_layer_saturation | critic_G_RMSE | water_n_action_change_rate | water_n_probability_l1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 2016 | 2 | 7200.1544 | 6655.9544 | 2.105 | 30.0 | 150.0 | 240.0 | 8.0 | 2.0 | 2 | 1 | 1 | 0.9995 | 0.2621 | 0.016 | 7.4657 | 0.1111 | 0.0127 |

## Result Manifest

```json
{
  "task": "219YCA_yca_lowIC_10y_six_weather_normobs_simple_profit_pilot",
  "status": "completed",
  "output_root": "benchmark_results/219YCA_yca_lowIC_normobs_smoke_seed0_v2",
  "record_md": "docs/219YCA_yca_lowIC_10y_six_weather_normobs_simple_profit_pilot_record.md",
  "elapsed_seconds": 44.88177407399053,
  "seeds": [
    0
  ],
  "actual_checkpoint_steps": [
    2016
  ],
  "primary_final_checkpoint": 20160,
  "preflight": "benchmark_results/219YCA_yca_lowIC_normobs_smoke_seed0_v2/configs/219YCA_preflight.json",
  "effective_training_contract": "benchmark_results/219YCA_yca_lowIC_normobs_smoke_seed0_v2/configs/219YCA_effective_training_contract.json",
  "checkpoint_inventory": "benchmark_results/219YCA_yca_lowIC_normobs_smoke_seed0_v2/tables/219YCA_checkpoint_inventory.csv",
  "checkpoint_summary": "benchmark_results/219YCA_yca_lowIC_normobs_smoke_seed0_v2/tables/219YCA_checkpoint_summary.csv",
  "episode_metrics": "benchmark_results/219YCA_yca_lowIC_normobs_smoke_seed0_v2/tables/219YCA_development_validation_episode_metrics.csv",
  "decision_states": "benchmark_results/219YCA_yca_lowIC_normobs_smoke_seed0_v2/tables/219YCA_development_validation_decision_states.csv",
  "state_sensitivity": "benchmark_results/219YCA_yca_lowIC_normobs_smoke_seed0_v2/tables/219YCA_development_validation_state_sensitivity.csv",
  "seed_results": [
    {
      "seed": 0,
      "status": "completed",
      "error": "",
      "checkpoints": [
        {
          "seed": 0,
          "checkpoint_step": 2016,
          "target_step": 2016,
          "model_path": "benchmark_results/219YCA_yca_lowIC_normobs_smoke_seed0_v2/models/YCA/YCA_normobs_simple_profit_seed0_ckpt2016.zip",
          "model_sha256": "22afac492d0572c35883ec9e29da6ce470bed86737b99b5827cf00077813a88b",
          "vecnormalize_path": "benchmark_results/219YCA_yca_lowIC_normobs_smoke_seed0_v2/models/YCA/YCA_normobs_simple_profit_seed0_ckpt2016_vecnormalize.pkl",
          "vecnormalize_sha256": "e0d50c3f40aa50598c10905f08893e8fe6edcff9bdee9e799464e1f5044312a1",
          "eval_years": "2014,2015",
          "rss_mb": 386.06640625,
          "status": "completed"
        }
      ]
    }
  ]
}
```
