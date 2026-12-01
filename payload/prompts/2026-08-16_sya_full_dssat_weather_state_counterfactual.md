# 137_00 SY full-DSSAT weather state counterfactual

## Objective

Use the already trained SY seed=0 rolling-7-day PPO checkpoints at 2K and 10K to test the indirect causal path:

`modified weather file -> DSSAT soil/crop state -> PPO observation -> action`.

This is a read-only evaluation. Do not train, resume training, select a new checkpoint, or run 25K/50K/75K/100K.

## Controlled scope

- Station: SYA/SY, originIC input root.
- Existing models only: 126_00 seed=0 checkpoints at 2,000 and 10,000 steps.
- Years: 2017, 2019, 2023.
- Weather variants: real, rain multiplied by 0.5, rain multiplied by 2.0.
- Modify only the rendered DSSAT `.WTH` copy for the current trajectory. Never modify source `.WTH` files.
- Keep the rolling 7-day forecast observation table unchanged. This deliberate isolation tests the indirect state path, not the direct forecast branch.
- Keep the accepted 16-action grid, reward, safety mask, native DSSAT linkage, and external-N setting unchanged. `dssat_auto_external_n` is not used.

## Required evidence

For every model × year × weather variant, save the daily trajectory with DAP, action, legal-mask status, safe action, `swfac`, `nstres`, `grnwt`, `topwt`, and cumulative irrigation/N. Save the rendered WTH path and a SHA-256 hash for provenance.

Compare each perturbed trajectory with the same model/year real-weather control at matched DAP/step:

1. weather perturbation reaches DSSAT (rendered WTH differs; source WTH hash is unchanged);
2. soil/crop state changes (`swfac`, `nstres`, `grnwt` or `topwt`);
3. action changes and action signatures;
4. all requested/safe actions remain on-grid and legal;
5. endpoint metrics are reported descriptively only; no new PPO superiority claim is allowed.

## Stop rules

- Stop immediately on any source-file modification, overwrite of an existing output root, invalid action, or DSSAT endpoint/provenance mismatch.
- Do not infer WP_ET if the trajectory does not export a valid ET denominator.
- If action changes are zero but state changes are nonzero, report “PPO receives indirect state signal but does not convert it into management changes”; do not call the weather experiment a failure.

## Execution

Run only inside container `nifty_taussig` with `/opt/gym_dssat_pdi/bin/python`. First run `--dry-run`; only if it passes run the serial read-only counterfactual. Keep memory bounded and do not run parallel DSSAT processes.
