# SYA seed3 mask-relaxed gap-3 25K checkpoint validation

## Authorization

The isolated 078 seed3 2K smoke passed the corrected mechanism gate. This task
may train one fresh 25,000-step SYA model and evaluate only its 25K checkpoint.
It must stop after the 25K validation summary and gate.

## Fixed contract

- Run serially in `nifty_taussig` with `/opt/gym_dssat_pdi/bin/python`.
- SYA originIC; train 2005--2013 and validate 2014--2023.
- Raw 032_22 observations; no normalization and no weather forecast.
- Keep the 16-action grid: irrigation `[0,15,30,45]` and N `[0,40,80,120]`.
- Keep seed 3 and PPO exactly as canonical 032_22: lr `3e-4`, gamma/GAE `1`,
  n_steps/batch `144`, 5 epochs, entropy `0.01`, clip `0.2`, networks `[64,64]`.
- Keep season limits, daily caps, DAP windows, reward, DSSAT input root, and
  evaluation years unchanged.

## Sole intervention

Keep only the already-approved mask intervention from 078: minimum days between
irrigation and fertilization are both 3 instead of 7. Do not change reward,
observation, action grid, network, learning rate, entropy coefficient, or seed.

## Gates and stop rule

1. Dry-run must verify the split, input root, seed, effective PPO kwargs, output
   root, and that the only intended difference from 076 is the two minimum-gap
   values.
2. Train from scratch to 25,000 steps. Save only the isolated 25K checkpoint.
3. Evaluate all ten validation years and record daily fields, mask-valid-action
   counts, legacy pair-set signatures, DAP-aware complete event signatures,
   requested/safe/raw/DSSAT transmission, and model provenance.
4. A successful 25K mechanism gate requires complete daily fields, all four
   transmission mismatch counts equal to zero, at least three nonzero action
   pairs, post-DAP1 actions in at least eight years, and at least two distinct
   complete DAP+action signatures across years.
5. Do not run 50K/75K/100K, five-scenario replay, or any second intervention in
   this task. If the gate fails, record the failure and stop.

## Safety

Use only the fresh `079` output root. Never overwrite 076, 078, or frozen
results. Stop on OOM, provenance mismatch, missing fields, or endpoint errors.
