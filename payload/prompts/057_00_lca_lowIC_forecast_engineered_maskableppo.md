# 057_00 LCA/LC lowIC engineered weather-forecast MaskablePPO prompt

## Objective

Open a conservative weather-forecast branch for the already acceptable LCA/LC lowIC result.

The forecast branch is only acceptable if it does not degrade the current no-forecast PPO in:

- yield;
- WP_ET;
- PFP_N.

If the forecast branch improves at least one metric without degrading the others, compare no-forecast vs forecast in the manuscript. If it is effectively tied, keep only the forecast branch in the main result and document the no-forecast branch as development provenance. If it degrades any core metric, archive it as a negative ablation and do not use it in the main paper.

## Controlled change

Change only the observation information structure:

- keep station/site/input profile: LCA / LC / lowIC;
- keep train years: 2005-2013;
- keep validation years: 2014-2023;
- keep action grid: irrigation [0, 15, 30, 45] mm and nitrogen [0, 40, 80, 120] kg/ha;
- keep reward, safety rules, seed, and PPO training budget;
- append engineered short-term weather forecast summaries.

## Forecast interpretation

This experiment uses historical WTH weather as a perfect short-term hindcast forecast. The future windows exclude the current date, so `rain_next3_mm` means rainfall from current date + 1 through current date + 3.

The appended features are normalized summaries, not raw weather vectors:

- next 3/7/14-day rainfall;
- past 7-day rainfall;
- next 7-day mean temperature and mean Tmax;
- next 7-day heat-day count;
- next 7-day solar radiation sum;
- heavy-rain, dry-spell, and N-leaching-risk flags.

This follows the forecast-informed control logic used in crop-model/MPC irrigation literature: the forecast should help the policy anticipate rainfall, heat, water deficit, and leaching risk, not merely increase state dimension.

## Required audit

Before formal 100K training, run the 2K smoke test and inspect:

- observation dimension increased by the expected forecast feature count;
- forecast calendar audit proves future windows start at current date + 1;
- daily CSV contains both raw forecast columns and normalized forecast observation columns;
- forecast columns vary within validation seasons;
- actions are legal and not concentrated only at DAP 1.

Formal training is allowed only after the matching 2K smoke result passes.
