# 079 YC lowIC fallback stability candidate: n_epochs=3, 25K

This is the pre-registered YC fallback after the `clip_range=0.1` candidate
failed its 25K checkpoint trajectory. Keep seed 0, lowIC inputs,
raw/no-forecast observation, the 16-action grid, reward, safety wrapper and
native DSSAT automatic irrigation unchanged. The only PPO change is
`n_epochs=3` instead of the baseline 5.

The matching `079_00` B_nepochs3 smoke must be present and technically valid.
Run one process in `nifty_taussig` using `/opt/gym_dssat_pdi/bin/python` for
25,000 timesteps, saving 5K/10K/25K checkpoints. Refuse existing output roots.
Audit each checkpoint for daily completeness, action-grid validity, all
transmission mismatches, post-DAP1 actions and late collapse. Use 2014--2018
for development and 2019--2023 for test. Do not run 50K/75K/100K. Do not
claim WP_ET until a complete isolated five-scenario replay with ETCP exists.
