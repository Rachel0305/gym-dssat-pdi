from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

out = Path(__file__).resolve().parents[1] / "results/seed_sensitivity_ppo_top8_20261120"
data = pd.read_csv(out / "input_cost_by_seed.csv")
methods = ["R3", "PPO Top 8", "A2C", "SAC"]
colors = ["#2BAD48", "#CC2580", "#D6A700", "#507C9B"]
fig, axes = plt.subplots(1, 5, figsize=(13, 3.8), sharey=True)
for ax, site in zip(axes, ["YC", "LC", "FQ", "SY", "HL"]):
    group = data[data.site.eq(site)]
    expert = group.loc[group.method.eq("Expert"), "input_cost"]
    assert len(expert) == 1
    assert expert.iloc[0] > 0
    ax.axhline(0, color="#555555", linestyle="--", lw=1)
    for x, (method, color) in enumerate(zip(methods, colors)):
        costs = group.loc[group.method.eq(method), "input_cost"]
        values = (100 * (1 - costs / expert.iloc[0])).sort_values()
        assert len(values) == 8 and values.notna().all()
        ax.scatter(x + np.linspace(-.17, .13, 8), values, color=color, s=25, alpha=.8)
        ax.errorbar(x+.25, values.mean(), yerr=values.std(ddof=1), fmt="o",
                    color="#222222", markersize=4, capsize=3, linewidth=1.2)
    ax.set_title(site)
    ax.set_xticks(range(4), ["R3", "PPO", "A2C", "SAC"])
    ax.set_xlim(-.42, 3.49)
    ax.grid(axis="y", alpha=.18)
axes[0].set_ylabel("Water and N cost saving vs. Expert (%)")
fig.legend(handles=[Line2D([], [], color="#555555", ls="--", label="Expert"),
                    axes[0].containers[0]], labels=["Expert", "Mean ± 1 SD"],
           loc="upper center", ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0, 1, .88))
for suffix in ("png", "pdf"):
    fig.savefig(out / f"seed_input_cost_saving_mean_sd.{suffix}", dpi=180)


