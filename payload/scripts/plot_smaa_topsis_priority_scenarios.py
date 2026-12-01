from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root = Path(__file__).resolve().parents[1]
out = root / "results/seed_sensitivity_ppo_top8_20261120"
data = pd.read_csv(out / "input_cost_by_site.csv")
sites = ["YC", "LC", "FQ", "SY", "HL"]
methods = ["R3", "PPO Top 8", "A2C", "SAC", "Expert"]
colors = ["#28965a", "#a52d72", "#a87100", "#376d9a", "#777777"]
priorities = ["Yield first", "Irrigation first", "Nitrogen first"]
criteria = ["yield_kg_ha", "irrigation_mm", "nitrogen_kg_ha"]
weights = np.random.default_rng(20261120).dirichlet([1, 1, 1], 60000)
rows = []
for site in sites:
    values = data[data.site.eq(site)].set_index("method").loc[methods, criteria].to_numpy()
    assert np.isfinite(values).all()
    # Keep criterion scaling fixed so the yield floor only changes eligibility.
    normalized = values / np.linalg.norm(values, axis=0) * [1, -1, -1]
    for floor in (0, .90, .95, 1.0):
        eligible = values[:, 0] >= floor * values[-1, 0]
        for j, priority in enumerate(priorities):
            w = weights[weights.argmax(axis=1) == j]
            z = w[:, None, :] * normalized[None, eligible, :]
            good = np.linalg.norm(z-z.max(axis=1, keepdims=True), axis=2)
            bad = np.linalg.norm(z-z.min(axis=1, keepdims=True), axis=2)
            score = np.divide(bad, good+bad, out=np.ones_like(bad), where=good+bad>0)
            wins = np.isclose(score, score.max(axis=1, keepdims=True), atol=1e-12, rtol=0)
            share = np.zeros(len(methods))
            share[eligible] = (wins / wins.sum(axis=1, keepdims=True)).mean(axis=0)
            assert np.isclose(share.sum(), 1)
            for method, ok, fraction in zip(methods, eligible, share):
                rows.append(dict(site=site, yield_floor_ratio=floor, priority=priority,
                                 method=method, eligible=ok, rank_1_pct=100*fraction, draws=len(w)))
result = pd.DataFrame(rows)
result.to_csv(out / "smaa_topsis_priority_scenarios.csv", index=False)

fig, axes = plt.subplots(2, 5, figsize=(13, 5.8), sharex=True, sharey=True)
for row, floor in enumerate((0, .95)):
    for col, site in enumerate(sites):
        ax = axes[row, col]
        subset = result[(result.site.eq(site)) & result.yield_floor_ratio.eq(floor)]
        bottom = np.zeros(3)
        for method, color in zip(methods, colors):
            v = subset[subset.method.eq(method)].set_index("priority").loc[priorities, "rank_1_pct"].to_numpy()
            ax.bar(range(3), v, bottom=bottom, width=.72, color=color, label="PPO" if method=="PPO Top 8" else method)
            bottom += v
        if row == 0:
            ax.set_title(site)
        ax.set_xticks(range(3), ["Yield", "Water", "N"])
        ax.set_ylim(0, 100)
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.grid(axis="y", alpha=.18)
axes[0,0].set_ylabel("First-place share\nNo yield floor")
axes[1,0].set_ylabel("First-place share\nYield ≥ 95% of Expert")
fig.legend(*axes[0,0].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False)
fig.supxlabel("Criterion assigned the largest weight")
fig.tight_layout(rect=(0, .035, 1, .93))
for fmt in ("png", "pdf"):
    fig.savefig(out / f"smaa_topsis_priority_scenarios.{fmt}", dpi=180)
plt.close(fig)
sel=result[result.yield_floor_ratio.eq(.95)]
print(sel.loc[sel.groupby(["site","priority"]).rank_1_pct.idxmax(),["site","priority","method","rank_1_pct"]].round(1).to_string(index=False))
