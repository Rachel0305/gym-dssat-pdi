"""Plot frozen PPO irrigation decisions under archived rainfall substitutions."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ppo_optimization_logging_104 import LoggedMaskablePPO
from run_sya_lowIC_binary_timing_forecast_normalized_maskableppo_043_02 import BASE_OBS_NAMES

RAIN = np.array([0, 5, 20, 40, 80, np.inf])
STRESS = np.array([0, .1, .25, .5, .75, 1.00001])
SITES = ["SY", "HL", "LC", "YC", "FQ"]

def probabilities(model, obs, masks):
    with torch.inference_mode():
        dist = model.policy.get_distribution(torch.as_tensor(obs), action_masks=masks)
        return dist.distribution.probs.cpu().numpy()

def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source = ROOT / "results/forecast_policy_response_127_20261027/frozen_plan.json"
    out = ROOT / "figures/ppo_forecast_decision_landscape_20261116"
    out.mkdir(exist_ok=True)
    sites = json.loads(source.read_text())["models"]
    records = []
    for item in sites:
        model = LoggedMaskablePPO.load(ROOT / item["model"], device="cpu")
        model.policy.set_training_mode(False)
        for year in item["years"]:
            rows = [json.loads(line) for line in (ROOT / year["trace"]).read_text().splitlines()]
            obs = np.array([r["obs"] for r in rows], dtype=np.float32)
            mask = np.array([r["mask"] for r in rows], dtype=bool)
            actions = np.array([r["action"] for r in rows])
            assert mask.shape[1] == 16
            assert np.array_equal(probabilities(model, obs, mask).argmax(1), actions)
            assert np.array_equal(actions // 4 == 0, [r["I"] == 0 for r in rows])
            tmax = np.array([r["pre_raw_weather"]["tmax"] for r in rows])
            cols = np.flatnonzero(np.isclose(obs[:, :-12], tmax[:, None], atol=1e-5).all(0))
            assert len(cols) == 1
            stress = obs[:, cols[0] - 1]
            rain = np.array([r["pre_action_raw_forecast"]["rain_next7_mm"] for r in rows])
            full_window = obs[:, -2] == 1
            state = np.flatnonzero(mask[:, :4].any(1) & mask[:, 4:].any(1) & (stress > 0) & (stress <= 1) & full_window)
            if not len(state):
                continue
            rng = np.random.default_rng(10000 + year["year"])
            # Carry the rain-derived dry-spell flag with the donor rainfall.
            donors = np.full((len(RAIN) - 1, len(state)), -1)
            for b, (low, high) in enumerate(zip(RAIN[:-1], RAIN[1:])):
                for flag in (0,):
                    pool = np.flatnonzero(full_window & (rain >= low) & (rain < high))
                    use = np.ones(len(state), dtype=bool)
                    if len(pool) and use.any():
                        donors[b, use] = rng.choice(pool, size=use.sum())
            shared = (donors >= 0).all(0)
            state, donors = state[shared], donors[:, shared]
            if not len(state):
                continue
            for b, donor in enumerate(donors):
                changed = obs[state].copy()
                changed[:, -12:-6] = obs[donor, -12:-6]
                changed[:, -1] = obs[donor, -1]
                pr = probabilities(model, changed, mask[state])
                wait = pr[:, :4].sum(1)
                dose = pr.argmax(1) // 4
                if b == 0:
                    ref_wait, ref_dose = wait, dose
                for idx, s in enumerate(state):
                    records.append((item["site"], item["seed"], year["year"], int(s), b,
                                    np.searchsorted(STRESS, stress[s], side="right") - 1,
                                    rain[donor[idx]], wait[idx], 100 * (wait[idx] - ref_wait[idx]),
                                    dose[idx] != ref_dose[idx]))
        del model
        print(item["site"], item["seed"], len(records), flush=True)
    states = pd.DataFrame(records, columns=["site", "seed", "year", "step", "rain_bin", "stress_bin",
                                             "donor_rain_mm", "p_wait", "delta_pp", "dose_changed"])
    assert len(states) and states.stress_bin.between(0, len(STRESS)-2).all()
    states.to_csv(out / "paired_states.csv", index=False)
    keys = ["site", "rain_bin", "stress_bin"]
    per_seed = states.groupby(keys + ["seed"]).agg(
        delta_pp=("delta_pp", "mean"), p_wait=("p_wait", "mean"),
        states=("step", "size"), changes=("dose_changed", "sum")).reset_index()
    cells = per_seed.groupby(keys).agg(delta_pp=("delta_pp", "mean"), p_wait=("p_wait", "mean"),
                                      states=("states", "sum"), seeds=("seed", "size"),
                                      changes=("changes", "sum")).reset_index()
    cells.to_csv(out / "cells.csv", index=False)
    shown = cells[(cells.states >= 20) & (cells.seeds >= 3)]
    assert len(shown)
    vmax = max(.01, shown.delta_pp.abs().max())
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                         "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 5, figsize=(12, 5), layout="constrained")
    for col, site in enumerate(SITES):
        for row, metric in enumerate(["p_wait", "delta_pp"]):
            ax = axes[row, col]
            data = shown[shown.site == site].pivot(index="rain_bin", columns="stress_bin", values=metric)
            z = data.reindex(index=range(5), columns=range(5)).to_numpy()
            ax.set_facecolor("#ededed")
            im = ax.imshow(z, origin="lower", aspect="auto", cmap="viridis" if row == 0 else "RdBu",
                           vmin=0 if row == 0 else -vmax, vmax=1 if row == 0 else vmax)
            if row == 0:
                ax.set_title(site, weight="bold")
            ax.set_xticks(range(5), ["0–0.10", "0.10–0.25", "0.25–0.50", "0.50–0.75", "0.75–1"], rotation=40)
            ax.set_yticks(range(5), ["0–<5", "5–<20", "20–<40", "40–<80", "≥80"])
            ax.tick_params(labelbottom=row == 1, labelleft=col == 0, length=0)
        axes[1, col].set_xlabel("DSSAT water stress (SWFAC)")
    for row, label in enumerate(["Probability of zero irrigation", "Change from <5 mm (percentage points)"]):
        axes[row, 0].set_ylabel("Forecast rain over 7 days (mm)")
        fig.colorbar(axes[row, -1].images[0], ax=axes[row], label=label, shrink=.84)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(out / f"decision_landscape.{suffix}", dpi=300)
    print(cells.groupby("site").agg(states=("states", "sum"), changes=("changes", "sum")))
    print("displayed cells", len(shown), "max absolute percentage-point change", vmax)

if __name__ == "__main__":
    main()

