# 059_00 LCA/LC lowIC stress-response reward MaskablePPO prompt

## Objective

Return to PPO reward design before continuing the weather-forecast branch.

The goal is to test whether a reward-only SWFAC/NSTRES stress-response signal can help PPO learn the process logic behind the strong stress-triggered auto baseline:

- apply water when water stress is present;
- apply nitrogen when nitrogen stress is present;
- avoid applying resources when stress is absent;
- reduce persistent stress after the action.

## Controlled change

Change only the reward:

- station/site/input: LCA / LC / lowIC;
- train years: 2005-2013;
- validation years: 2014-2023;
- action grid: irrigation [0, 15, 30, 45] mm and nitrogen [0, 40, 80, 120] kg/ha;
- no weather forecast features;
- no observation normalization;
- no action-grid change;
- no first-pass DAP90 nitrogen safety override.

## Reward logic

The wrapper reads `swfac` and `nstres` before the action, then records stress after the action.

It adds:

- small bonus for irrigation under water stress;
- small bonus for fertilization under nitrogen stress;
- penalty for no response when stress is present;
- penalty for irrigation/fertilization when stress is absent;
- process penalty for post-step water/nitrogen stress;
- DAP1 positive-action penalty to discourage early dumping.

The reward branch is not exact imitation of the auto controller. It is rule-shaped reward guidance intended to test whether PPO can discover a stress-triggered policy.

## Required smoke audit

Before 100K formal training:

- run 2K smoke;
- verify stress-response reward columns appear in daily CSV;
- verify the stress-response reward is nonzero on at least some days;
- verify actions remain on the declared grid;
- verify positive actions are not all concentrated at DAP1.

Formal 100K training is allowed only after the matching 2K smoke result passes.
