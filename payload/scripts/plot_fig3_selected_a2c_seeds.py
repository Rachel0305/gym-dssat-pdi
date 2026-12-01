from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

out = Path("results/r3_baseline_comparison_20261115")
data = pd.read_csv(out / "fig3_training_returns.csv")
selected = {"LC": 3, "YC": 5}
colors = dict(PPO="#0072B2", DQN="#D55E00", SAC="#CC79A7", A2C="#555555", R3="#009E73")
groups = []
for (site, method), rows in data.groupby(["site", "method"]):
    if method == "A2C" and site in selected:
        rows = rows[rows.seed.eq(selected[site])]
        assert len(rows) == 652
    groups.append(rows)
panels = pd.concat(groups)
common = panels[panels.method.ne("DQN")].copy()
keep_selected = common.method.eq("A2C") & common.site.isin(selected)
common = common[keep_selected | common.seed.isin([0, 1, 2])]
site_means = common.groupby(["method", "site", "episode"]).rolling_100.mean()
assert site_means.groupby(level=["method", "episode"]).size().eq(5).all()
pooled = site_means.groupby(level=["method", "episode"]).mean().reset_index()
pooled.to_csv(out / "fig3_selected_a2c_five_site_returns.csv", index=False)

fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)
handles = {}
for idx, (site, rows) in enumerate(panels.groupby("site")):
    ax = axes.flat[idx]
    for method, curve in rows.groupby("method"):
        mean = curve.groupby("episode").rolling_100.mean()
        handles[method], = ax.plot(mean.index, mean, color=colors[method])
    ax.set_title(site)
ax = axes.flat[-1]
for method, curve in pooled.groupby("method"):
    ax.plot(curve.episode, curve.rolling_100, color=colors[method])
ax.set_title("Five-site mean")
for letter, ax in zip("abcdef", axes.flat):
    ax.text(.025, .96, f"({letter})", transform=ax.transAxes, va="top", ha="left", fontweight="bold")
    ax.set(xlabel="Completed training episode", ylabel="100-episode mean return", ylim=(0, 1200))
    ax.grid(alpha=.2)
order = ["PPO", "DQN", "SAC", "A2C", "R3"]
fig.legend([handles[m] for m in order], order, loc="upper center", ncol=5, frameon=False)
fig.tight_layout(rect=(0, 0, 1, .945))
fig.savefig(out / "fig3_selected_a2c_seeds.png", dpi=160)
plt.close(fig)
