# 061_00 LC weather-augmentation smoke

Goal: test whether rainfall perturbation during training can break fixed DAP/resource templates.

- Train on LC original train years plus early-dry, mid-dry, and early-wet pseudo-year variants.
- Validate only on original LC 2014-2023 years.
- First smoke changes rainfall only; temperature is unchanged.
