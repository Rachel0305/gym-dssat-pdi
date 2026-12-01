# 079 YC lowIC selected stability candidate: clip_range=0.1, 25K

This is the single selected YC candidate after the 079 2K smoke comparison.
Keep seed 0, lowIC inputs, raw/no-forecast observation, the 16-action grid,
reward, safety wrapper and native DSSAT automatic irrigation unchanged. The
only PPO change is `clip_range=0.1` instead of the baseline 0.2.

Run only 25,000 timesteps and save checkpoints at 5K, 10K and 25K. The
completed `079_00` A_clip010 smoke must be present and technically valid
before training. Use one process in `nifty_taussig` with
`/opt/gym_dssat_pdi/bin/python`; refuse existing output roots.

Audit each checkpoint for daily completeness, action-grid validity, all
request-to-safe/raw-to-safe/safe-to-DSSAT transmission mismatches, post-DAP1
actions and late policy collapse. Select development behavior only on
2014--2018; reserve 2019--2023 for testing. Do not run 50K/75K/100K. Do not
claim WP_ET until an isolated full five-scenario replay with ETCP is complete.
