# Paired no-forecast 5K independent-seed validation

## Purpose

Train no-forecast controls for the already completed E2 forecast models at seed1 and seed2. The only observation difference is that no future-weather vector is supplied; all other conditions must remain paired.

## Fixed conditions

- SYA/SY, originIC, train years 2005--2013, validation years 2014--2023.
- MaskablePPO, 16 combined actions: irrigation [0,15,30,45] mm and nitrogen [0,40,80,120] kg/ha.
- Raw 046_02 observation, no normalization, no weather forecast, same reward, safety masks, input root, and year split as E2.
- No native DSSAT automatic irrigation and no external-N controller.
- Actual engine seed must equal the requested seed; config seed alone is not sufficient.
- Checkpoints only at 2K and 5K; no 10K or longer training.

## Execution gate

1. Run a dry-run for the requested seed.
2. Run a 2K smoke and require legal-grid, transmission, post-DAP1 action, and action-diversity gates.
3. Only after that smoke passes, run the 5K formal control.
4. Compare against the matching E2 seed at the same checkpoint and validation year.

## Interpretation

Report yield, irrigation, nitrogen, PFP_N, action changes, and action signatures. WP_ET remains unavailable unless valid ETCP is present. This control does not establish forecast superiority by itself; it provides the paired counterfactual required for that claim.
