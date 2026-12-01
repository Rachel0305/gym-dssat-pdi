# 075 SY seed3 canonical 032_22 smoke

This is the second and final additional seed attempt permitted by the
pre-registered SY stability plan (seed2 and seed3 after the seed1 reference;
seed4 may be used only if explicitly authorized as the last permitted attempt).

Run only a 2K smoke under the exact same canonical contract as SY seed1:
`nifty_taussig`, `/opt/gym_dssat_pdi/bin/python`, originIC, train 2005--2013,
validate 2014--2023, raw/no-forecast observations, 16 actions
`[0,15,30,45] x [0,40,80,120]`, PPO `[64,64]`, lr `3e-4`, gamma/GAE `1`,
144-step rollout/batch, 5 epochs, entropy `0.01`, clip `0.2`.

Use the 074 runner with the seed3 plan override. Do not run 25K/100K. Require
complete daily files, zero transmission mismatches, at least three nonzero
action pairs, post-DAP1 actions in at least eight years, and at least two
cross-year action signatures. Record pass/fail and stop on the gate.
