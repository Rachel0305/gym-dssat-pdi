# YC PPO Original seed1 75K→100K collapse diagnostic

## Conclusion first

Observed behavior changes from a stable high-investment/high-yield policy at 75K to a low-investment/low-yield policy at 100K: mean yield `8202.778 -> 5348.288` kg/ha, irrigation `214.500 -> 45.000` mm, and N `240.000 -> 40.000` kg/ha.
Primary mechanism classification: **LARGE_UPDATE_INSTABILITY**. Secondary interpretation: Policy concentration is a supported secondary component, but not by itself the causal root cause.

## Scope and evidence gate

Only Original PPO, seed1, checkpoints 75K and 100K, validation years 2014–2023 were analyzed. No training, retuning, new seed, site, reward, state, action, or mask change was performed.
- Existing validation files: `benchmark_results/222YCA_O1_yc_v1_original_seed1/evaluation/032_22_checkpoint_validation_summary.csv` and daily outputs under `benchmark_results/222YCA_O1_yc_v1_original_seed1/daily_outputs/YCA`.
- Deterministic replay parity: `PASS`; rows `20`; evidence `results/yc_ppo_orig_s1_replay_parity.csv`.
- Because parity is `PASS`, replay states/probabilities are allowed for mechanism interpretation.

## 1. Behavior-layer collapse

75K: mean yield `8202.778` kg/ha, I `214.500` mm, N `240.000` kg/ha; mean I-positive action count `11.3`, N-positive count `6.0`.
100K: mean yield `5348.288` kg/ha, I `45.000` mm, N `40.000` kg/ha; mean I-positive action count `1.0`, N-positive count `1.0`.
The per-year behavior table records the complete selected action sequence, first non-noop action, positive-action counts, and invalid/fallback counts. It is descriptive only; it does not assign cause.

## 2. Same-state policy distribution

The fixed-state panel contains `2018` state-level 75K-vs-100K comparisons from real 75K and 100K rollouts. Each row uses the same observation and same mask for both policies; KL directions and Jensen–Shannon divergence use the legal action set and masked probabilities normalized over legal actions.
- Fixed-state evidence: `results/yc_ppo_orig_s1_fixed_state_policy_distribution.csv` and `results/yc_ppo_orig_s1_fixed_state_policy_shift_summary.csv`.
- The DAP1 pre-action anchor is identified by `rollout_step=0` (the replay observation carries `dap=0` before the DAP1 action): all `20` cross-checks select action 13 (`I45/N40`) at both checkpoints; mean top1 probability `0.9568 -> 0.9756`, margin `0.9403 -> 0.9681`, entropy `0.2716 -> 0.1647`, P(N>0) `0.9758 -> 0.9833`, and P(no-op) `0.0034 -> 0.0076`.
- Daily source-policy evidence: `results/yc_ppo_orig_s1_daily_policy_distribution.csv`.
- Stress-category coverage is data-dependent; absent categories are not constructed. The category summary below is empty when the parity gate fails.

|   source_checkpoint | stress_category   |   state_count |   top1_changed_fraction |   mean_entropy_delta |   mean_margin_delta |   mean_top1_probability_delta |   mean_P_N_delta |
|--------------------:|:------------------|--------------:|------------------------:|---------------------:|--------------------:|------------------------------:|-----------------:|
|               75000 | early-no-stress   |           123 |               0.0325203 |            -0.12187  |           0.0624527 |                     0.0381494 |       0.0806454  |
|               75000 | other             |           893 |               0.166853  |            -0.101366 |           0.0673551 |                     0.0383748 |       0.00107435 |
|              100000 | N-stress          |           382 |               1         |            -1.27728  |           0.683039  |                     0.49679   |       0.103181   |
|              100000 | dual-stress       |            81 |               1         |            -1.06238  |           0.539771  |                     0.399769  |       0.0732836  |
|              100000 | early-no-stress   |           123 |               0.170732  |            -0.248838 |           0.143862  |                     0.0941634 |       0.0819117  |
|              100000 | other             |           370 |               0.951351  |            -1.394    |           0.764359  |                     0.537504  |       0.0502588  |
|              100000 | water-stress      |            46 |               1         |            -1.40479  |           0.743151  |                     0.545685  |       0.109294   |

## 3. Training-update metrics

TensorBoard source `benchmark_results/222YCA_O1_yc_v1_original_seed1/tensorboard/YCA/MaskablePPO_1/events.out.tfevents.1789040592.b2fd6726c8c1.4156.0` contains `175` focused aligned rows and the requested update-level fields where available. The raw 75K–100K table is `results/yc_ppo_orig_s1_75k_100k_training_metrics.csv`; robust descriptive window summaries are `results/yc_ppo_orig_s1_training_metric_windows.csv`.
The robust update comparison is: `{"approx_kl": {"pre75_median": 4.230160266160965e-05, "pre75_q75": 9.135808795690536e-05, "late_medians": {"85–90K": 0.0003997543826699257, "90–95K": 0.0006309515447355807, "95–100K": 0.00029882929811719805}, "late_windows_median_above_pre75_q75": ["85–90K", "90–95K", "95–100K"]}, "clip_fraction": {"pre75_median": 0.0, "pre75_q75": 0.0, "late_medians": {"85–90K": 0.0027777778450399637, "90–95K": 0.0013888889225199819, "95–100K": 0.0}, "late_windows_median_positive": ["85–90K", "90–95K"]}, "policy_gradient_loss": {"pre75_median": -0.0006155254668556154, "pre75_q25": -0.001090997364372015, "pre75_q75": -0.00025540872593410313, "late_medians": {"85–90K": -0.001407788135111332, "90–95K": -0.001477306941524148, "95–100K": -0.0009111461695283651}}}`. In particular, the 85–90K, 90–95K, and 95–100K `approx_kl` window medians are compared with the pre-75K q75, and positive `clip_fraction` medians are explicitly recorded; this supports an update-level warning without inventing a tuned anomaly cutoff.

| window   | metric               |   count |         mean |       median |         std |           min |          q25 |          q75 |          max |
|:---------|:---------------------|--------:|-------------:|-------------:|------------:|--------------:|-------------:|-------------:|-------------:|
| pre-75K  | approx_kl            |     519 |  7.07416e-05 |  4.23016e-05 | 7.87494e-05 |   1.10858e-06 |  2.21761e-05 |  9.13581e-05 |  0.00055196  |
| pre-75K  | clip_fraction        |     519 |  4.01413e-05 |  0           | 0.000314535 |   0           |  0           |  0           |  0.00416667  |
| pre-75K  | entropy_loss         |     519 | -0.145025    | -0.141708    | 0.0361575   |  -0.298609    | -0.166451    | -0.119132    | -0.0621504   |
| pre-75K  | explained_variance   |     519 |  0.493371    |  0.669717    | 0.790236    | -13.3548      |  0.39644     |  0.819657    |  0.973668    |
| pre-75K  | policy_gradient_loss |     519 | -0.000815645 | -0.000615525 | 0.000819134 |  -0.00552552  | -0.001091    | -0.000255409 |  0.000493833 |
| pre-75K  | value_loss           |     519 |  0.0719784   |  0.020788    | 0.181314    |   0.00118977  |  0.00812314  |  0.0571369   |  2.30943     |
| 75–80K   | approx_kl            |      35 |  0.000144215 |  6.89687e-05 | 0.000171257 |   1.05051e-05 |  3.00826e-05 |  0.000166822 |  0.000621514 |
| 75–80K   | clip_fraction        |      35 |  0.000595238 |  0           | 0.00118071  |   0           |  0           |  0           |  0.00416667  |
| 75–80K   | entropy_loss         |      35 | -0.0846548   | -0.0810869   | 0.0247005   |  -0.163969    | -0.0961343   | -0.0688958   | -0.0400703   |
| 75–80K   | explained_variance   |      35 |  0.677469    |  0.834252    | 0.31216     |  -0.304243    |  0.574604    |  0.895845    |  0.924377    |
| 75–80K   | policy_gradient_loss |      35 | -0.00105672  | -0.000710675 | 0.00111495  |  -0.00425309  | -0.000928972 | -0.000381513 |  3.75049e-05 |
| 75–80K   | value_loss           |      35 |  0.0225824   |  0.0110959   | 0.0277475   |   0.00296023  |  0.0058901   |  0.0321543   |  0.146803    |
| 80–85K   | approx_kl            |      35 |  0.000102278 |  5.15643e-05 | 0.000135623 |   1.87268e-06 |  3.01466e-05 |  0.000103288 |  0.000674244 |
| 80–85K   | clip_fraction        |      35 |  0.000357143 |  0           | 0.0011345   |   0           |  0           |  0           |  0.00555556  |
| 80–85K   | entropy_loss         |      35 | -0.0956678   | -0.0958753   | 0.0254403   |  -0.149467    | -0.106733    | -0.0759048   | -0.0502482   |
| 80–85K   | explained_variance   |      35 |  0.601319    |  0.750696    | 0.353491    |  -0.383693    |  0.540481    |  0.837047    |  0.942228    |
| 80–85K   | policy_gradient_loss |      35 | -0.000677067 | -0.000491824 | 0.000740471 |  -0.00326463  | -0.000847061 | -0.000212421 |  0.000318561 |
| 80–85K   | value_loss           |      35 |  0.0575796   |  0.0186211   | 0.0999355   |   0.00268225  |  0.00690771  |  0.0468615   |  0.420527    |
| 85–90K   | approx_kl            |      34 |  0.00089371  |  0.000399754 | 0.00110609  |   7.7676e-06  |  0.000198349 |  0.00126615  |  0.00389959  |
| 85–90K   | clip_fraction        |      34 |  0.00396242  |  0.00277778  | 0.00495646  |   0           |  0           |  0.00555556  |  0.0194444   |
| 85–90K   | entropy_loss         |      34 | -0.156685    | -0.141211    | 0.0573761   |  -0.350664    | -0.187624    | -0.123351    | -0.0831567   |
| 85–90K   | explained_variance   |      34 |  0.652033    |  0.733902    | 0.284617    |  -0.190883    |  0.579114    |  0.861124    |  0.904642    |
| 85–90K   | policy_gradient_loss |      34 | -0.00156152  | -0.00140779  | 0.00126089  |  -0.00451502  | -0.00190459  | -0.000694366 |  0.000183078 |
| 85–90K   | value_loss           |      34 |  0.0388107   |  0.0162471   | 0.0602865   |   0.00319907  |  0.00969989  |  0.0410122   |  0.261041    |
| 90–95K   | approx_kl            |      35 |  0.000878497 |  0.000630952 | 0.000811689 |   6.15793e-05 |  0.000324442 |  0.00112417  |  0.00319476  |
| 90–95K   | clip_fraction        |      35 |  0.00329365  |  0.00138889  | 0.00569759  |   0           |  0           |  0.00416667  |  0.0305556   |
| 90–95K   | entropy_loss         |      35 | -0.282415    | -0.275949    | 0.0710589   |  -0.463399    | -0.308518    | -0.235614    | -0.181344    |
| 90–95K   | explained_variance   |      35 |  0.685191    |  0.803776    | 0.341787    |  -0.392383    |  0.719997    |  0.868346    |  0.917072    |
| 90–95K   | policy_gradient_loss |      35 | -0.00150213  | -0.00147731  | 0.00177357  |  -0.00622539  | -0.00238097  | -0.000365032 |  0.00177707  |
| 90–95K   | value_loss           |      35 |  0.057158    |  0.0257364   | 0.0885623   |   0.00381735  |  0.0134305   |  0.0609713   |  0.466985    |
| 95–100K  | approx_kl            |      36 |  0.00080321  |  0.000298829 | 0.0012328   |   1.8701e-05  |  8.95871e-05 |  0.000810852 |  0.00476339  |
| 95–100K  | clip_fraction        |      36 |  0.00192901  |  0           | 0.00447014  |   0           |  0           |  0.00138889  |  0.0208333   |
| 95–100K  | entropy_loss         |      36 | -0.268237    | -0.263347    | 0.0726517   |  -0.473124    | -0.311964    | -0.217338    | -0.138142    |
| 95–100K  | explained_variance   |      36 |  0.480108    |  0.662162    | 0.59257     |  -1.76653     |  0.466676    |  0.825333    |  0.936323    |
| 95–100K  | policy_gradient_loss |      36 | -0.00140569  | -0.000911146 | 0.00180005  |  -0.00807016  | -0.00189514  | -0.000206342 |  0.000811581 |
| 95–100K  | value_loss           |      36 |  0.0511842   |  0.0217211   | 0.138949    |   0.00283425  |  0.0102329   |  0.0335183   |  0.845262    |

## 4. Hypothesis assessment

| hypothesis                                      | classification        | interpretation_boundary                                                                                                                                                                                                  |
|:------------------------------------------------|:----------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| H1_policy_concentration_entropy_collapse        | PARTIALLY_SUPPORTED   | Mean entropy/margin directions support a concentration component, but only 56.1% of fixed-state rows move in that direction and DAP1 is already concentrated at both checkpoints; this is not a causal root-cause claim. |
| H2_large_or_unstable_policy_updates             | SUPPORTED             | The late-window KL/clip displacement supports an update-instability component, but without intermediate policy snapshots it does not prove the update that caused the collapse.                                          |
| H3_value_function_instability_precedes_collapse | INSUFFICIENT_EVIDENCE | Value instability preceding collapse is not established; report only the observed association/limitation, never precedence.                                                                                              |
| H4_quiet_gradual_policy_drift                   | NOT_SUPPORTED         | A quiet-drift classification requires no clear aggregate update warning; the late KL/clip displacement prevents that stronger classification here.                                                                       |

H2 and H3 are not turned into causal claims. In particular, with only 75K and 100K policy snapshots, the evidence can localize the change to the interval but cannot identify the exact update at which the policy flipped or prove that value instability preceded it.

## Answers to the six required questions

1. 75K→100K: the policy moves from high-yield, roughly I≈214.5/N≈240 behavior to low-yield, roughly I≈45/N≈40 behavior; the per-year table gives the exact sequences.
2. Same fixed states: `yes, subject to replay parity`; see top1 probability, margin, entropy, and KL columns.
3. Entropy/margin support for concentration: `PARTIALLY_SUPPORTED`.
4. Approx-KL/clip-fraction evidence: `SUPPORTED`; late-window displacement is descriptive and no exact onset or causal update is claimed.
5. Value-loss/explained-variance evidence: no clear sustained value instability is shown, and precedence is not established; only an association/limitation statement is allowed.
6. Best-supported collapse type: `LARGE_UPDATE_INSTABILITY`.

## Change boundary and stop rule

This was a read-only diagnostic. Existing PPO/DSSAT code, reward, raw observation, action space, mask, constraints, training years, and hyperparameters were not changed. No stabilization intervention was implemented, no new seed/site/variant was run, and no parameter recommendation is made here.

## Required outputs

- `results/yc_ppo_orig_s1_75k_100k_behavior_summary.csv`
- `results/yc_ppo_orig_s1_replay_parity.csv`; `results/yc_ppo_orig_s1_daily_policy_distribution.csv`
- `results/yc_ppo_orig_s1_fixed_state_policy_distribution.csv`; `results/yc_ppo_orig_s1_fixed_state_policy_shift_summary.csv`
- `results/yc_ppo_orig_s1_75k_100k_training_metrics.csv`; `results/yc_ppo_orig_s1_training_metric_windows.csv`
- `results/yc_ppo_orig_s1_collapse_hypothesis_evidence.csv`

YC_PPO_ORIG_S1_COLLAPSE_DIAGNOSTIC_COMPLETE
