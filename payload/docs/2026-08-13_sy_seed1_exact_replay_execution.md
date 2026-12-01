# SY seed1 exact-contract checkpoint replay execution

## Scope and safety

This execution followed the 071 provenance audit and 072 exact-contract closure.
It ran serially in `nifty_taussig` with `/opt/gym_dssat_pdi/bin/python`, without
training, and used new isolated output roots for checkpoints 25K, 50K, 75K, and
100K. PPO replay used the 032_22 raw 16-action direct-evaluator contract; the
legacy 046_06/042_10/040_36 wrapper was not used. Frozen baseline snapshots were
read-only inputs.

## Endpoint gate

All 40 PPO year/checkpoint replays passed the fixed `<=0.5 kg/ha` endpoint
reproduction gate. The maximum absolute display-rounding difference was below
0.5 kg/ha for every checkpoint. Therefore no mixed-source daily curve or
checkpoint was admitted.

## Five-scenario means (10 validation years)

| PPO checkpoint | PPO yield (kg/ha) | PPO WP_ET (kg/m3) | PPO PFP_N (kg/kg) | irrigation (mm) | nitrogen (kg/ha) | yield wins / 10 | WP_ET wins / 10 | PFP_N wins / 10 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25K | 9949.6 | 2.153 | 49.75 | 135.0 | 200.0 | 4 | 4 | 0 |
| 50K | 10078.8 | 2.104 | 41.99 | 150.0 | 240.0 | 4 | 3 | 0 |
| 75K | 9960.2 | 2.055 | 41.50 | 150.0 | 240.0 | 4 | 1 | 0 |
| 100K | 10240.0 | 2.255 | 42.67 | 136.5 | 240.0 | 5 | 7 | 0 |

Wins are counted against the best of the four non-PPO scenarios within the
same year and metric, not against a pooled average. PFP_N has no PPO wins in
any checkpoint because the external-auto-N scenario has a much larger reported
PFP_N under its own nitrogen-control rule.

## Decision

Within seed1, 100K is the strongest checkpoint by mean yield and WP_ET and has
the most year-level wins. This is evidence for a seed1 checkpoint-selection
candidate, not a final frozen paper result: the 100K action audit still needs
to be combined with an independent seed and the pre-registered stability
criterion. The 25K/50K/75K outputs remain valid comparison checkpoints, but no
claim of universal PPO superiority is supported.

## Seed inventory and comparability correction

SY already has two completed PPO seeds:

- `seed=0`: the completed `046_10_sya_originIC_expanded_action_maskableppo`
  run, with 25K/50K/75K/100K models;
- `seed=1`: the `070_00_sya_originIC_seed1_maskableppo_100k` continuation, with
  the exact-contract replay reported above.

They should not yet be presented as a strict same-contract two-seed experiment.
The 046_10 runner calls the 042_10/040_36 patch path and therefore inherits the
late-irrigation-reserve wrapper, whereas 070 and the 071/072 closure use the
032_22 raw 16-action direct-evaluator contract. The seed0 result is valid
historical evidence, but a strict cross-seed claim requires either a contract
alignment audit/re-evaluation or a second seed trained under the canonical
032_22 contract.

## Output roots

- `benchmark_results/073_00_sya_seed1_ckpt25k_exact_five_scenario_replay`
- `benchmark_results/073_00_sya_seed1_ckpt50k_exact_five_scenario_replay`
- `benchmark_results/073_00_sya_seed1_ckpt75k_exact_five_scenario_replay`
- `benchmark_results/073_00_sya_seed1_ckpt100k_exact_five_scenario_replay`

Each root contains `evaluation/073_endpoint_audit.csv`,
`evaluation/073_five_scenario_metrics.csv`, and
`daily_outputs/073_five_scenario_daily.csv`.
