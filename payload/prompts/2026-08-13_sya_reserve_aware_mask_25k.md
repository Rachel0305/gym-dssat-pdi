# SYA seed3 reserve-aware mask 25K checkpoint validation

## Authorization

The isolated 083 reserve-aware-mask 2K smoke passed the corrected mechanism
gate. This task may train one fresh 25,000-step SYA model and evaluate only its
25K checkpoint.

## Frozen contract

- Run serially in `nifty_taussig` with `/opt/gym_dssat_pdi/bin/python`.
- SYA originIC; train 2005--2013 and validate 2014--2023.
- Raw 032_22 observations; no normalization and no weather forecast.
- Keep the 16-action grid: irrigation `[0,15,30,45]` and N `[0,40,80,120]`.
- Keep seed 3 and canonical PPO: lr `3e-4`, gamma/GAE `1`, n_steps/batch
  `144`, five epochs, entropy `0.01`, clip `0.2`, networks `[64,64]`.
- Keep canonical reward, daily caps, DAP windows, season limits, input root,
  and train/validation years.

## Sole intervention

Use the approved reserve-aware action mask from 083. Before the irrigation
window ends, preserve at least `15 mm` of remaining seasonal irrigation budget;
before the fertilization window ends, preserve at least `40 kg/ha` of remaining
seasonal N budget. Release each reserve on its last allowed DAP. Keep the
canonical 7-day gaps and all other legality rules unchanged.

## Gates and stop rule

1. Dry-run must verify the split, input root, seed, effective PPO kwargs, output
   root, canonical 7-day gaps, and reserve values.
2. Train from scratch to 25,000 steps and save only the isolated 25K checkpoint.
3. Evaluate all ten validation years. Record pre/post mask counts, daily fields,
   DAP-aware complete event signatures, action transmission mismatch counts,
   model provenance, and reserve legality statistics.
4. A successful 25K gate requires complete fields, all four transmission
   mismatch counts equal to zero, at least three nonzero action pairs,
   post-DAP1 actions in at least eight years, and at least two distinct complete
   DAP+action signatures across years.
5. Do not run 50K/75K/100K or five-scenario replay in this task. If the gate
   fails, record and stop.

## Safety

Use only fresh output root `084`. Never overwrite 076, 078, 079, 080, 081, or
083. Stop on OOM, missing fields, provenance mismatch, or endpoint errors. Do
not infer WP_ET or yield wins from this direct checkpoint validation.
