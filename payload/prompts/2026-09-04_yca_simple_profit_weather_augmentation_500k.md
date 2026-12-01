# 218YCA YC simple-profit weather augmentation 500K

This is the explicitly authorized 500K formal continuation after the 217YCA
2K smoke passed. Use the same isolated YC lowIC six-weather bank, balanced
scenario sampler, 16-action grid, raw observation contract and safety rules.

The reward is only the terminal simple objective:
`grain_yield - 1.1*irrigation_mm - 1.58*nitrogen_kg_ha`, scaled by 0.001.
Water-stress and nitrogen-stress relief terms are zero. Save checkpoints at
2K, 5K, 10K, 25K, 50K, 100K, 150K, 200K, 300K, 400K and 500K. Keep the
single-process bounded-cache memory guard enabled.
