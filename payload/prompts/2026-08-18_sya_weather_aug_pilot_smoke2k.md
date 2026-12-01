# 161 SYA 2005 weather-augmentation pilot smoke

## Objective

Test the first end-to-end connection between the existing mechanism-informed
weather scenario bank and the SYA PPO water-nitrogen environment.

## Controlled scope

- Station: SYA / SY.
- Training source year: 2005 only.
- Training weather scenarios: original, early_dry, mid_dry, late_dry,
  early_wet, and mid_wet.
- Validation: SYA 2014 original weather only; this is a smoke validation, not
  the formal 2014-2023 validation set.
- Weather source: existing `160_multisite_weather_scenario_bank_v1` files.
- Weather perturbation: rainfall only; SRAD, TMAX, and TMIN are unchanged.
- Static inputs: cultivar, soil, MZX, reward, observation contract, action
  safety, and PPO hyperparameters remain inherited from the SYA 046_02/046_10
  framework.
- Actions: irrigation [0, 15, 30, 45] mm and nitrogen [0, 40, 80, 120]
  kg/ha.
- Training: 2,000 timesteps, checkpoints at 1,000 and 2,000.

## Provenance and safety

- Do not edit canonical WTH, SOL, CUL, or MZX files.
- Do not regenerate or overwrite the 160 scenario bank.
- Write all outputs under a new `161_*` result directory.
- Keep the original validation year unchanged.
- If an existing completed 161 result is found, stop rather than overwrite it.

## Required audits

1. Verify that the manifest contains exactly six SYA 2005 training rows and
   that every target WTH exists.
2. Verify that the six training WTH files differ from SYA 2005 only in RAIN
   values and that the original and validation WTH hashes are preserved.
3. Verify that static input files in the target SY directory match the source
   input root.
4. Run the 2K PPO smoke inside the project container.
5. Record completion, checkpoint files, episode/reset counts, validation
   outputs, and any action/weather response evidence.

## Interpretation boundary

This smoke tests data wiring, DSSAT execution, and initial policy response. It
does not establish PPO superiority, cross-year generalization, or superiority
over the recorded farmer template.
