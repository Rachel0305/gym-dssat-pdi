# 081 YC lowIC n_epochs=3 10K native-automatic-irrigation replay

This is an isolated evaluation-only task. Load the already completed seed-0
YC `n_epochs=3` checkpoint at 10,000 timesteps from
`benchmark_results/079_02_yca_lowIC_nepochs3_25k/`.

Use the lowIC YC input profile, the original raw/no-forecast observation
contract, the 16-action grid, and the existing seed/config provenance. Compare
PPO against exactly four scenarios: null, recorded farmer template, official
extension expert, and native DSSAT automatic irrigation (`dssat_auto`). Do not
invoke `dssat_auto_external_n` or any external nitrogen controller.

Replay validation years 2014--2023, verify every PPO endpoint against its saved
10K validation yield with the registered tolerance, and calculate yield, ETCP,
`WP_ET`, `PFP_N`, irrigation, nitrogen, stress, action events, and PPO gaps
against the best non-PPO scenario. Write all artifacts under a new 081 output
root. This task must not train, overwrite old outputs, or start 25K/50K/75K/100K.
