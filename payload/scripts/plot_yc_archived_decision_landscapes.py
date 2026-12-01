from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

base = Path("results/yc_five_algorithm_decision_case_20261115")
out = Path("figures/yc_archived_decision_landscapes_20261116")
out.mkdir(exist_ok=True)
d = pd.read_csv(base / "daily_measures.csv", parse_dates=["date"])
assert d.groupby("date").rain.nunique().max() == 1
rain = d.drop_duplicates("date").set_index("date").rain.sort_index().asfreq("D")
rain = rain.shift().rolling(7, min_periods=7).sum()
methods = ["A2C", "SAC", "R3"]
fig, axes = plt.subplots(1, 3, figsize=(9, 3.35), sharey=True, layout="constrained")
tables = []
for ax, method in zip(axes, methods):
    frames = []
    field = "swfac" if method == "R3" else "water_stress_index_wspd"
    for (_, source), g in d[d.method.eq(method)].groupby(["year", "source"]):
        daily = pd.read_csv(source, usecols=lambda c: c in {"date", field, "scenario"}, parse_dates=["date"])
        if "scenario" in daily:
            daily = daily[daily.scenario.str.lower().eq("rl_candidate")]
        daily["date"] = pd.to_datetime(daily["date"], format="mixed").dt.normalize()
        lookup = daily.groupby("date")[field].last()
        g = g.copy()
        g["stress"] = lookup.reindex(g.date - pd.Timedelta(days=1)).to_numpy()
        frames.append(g)
    x = pd.concat(frames)
    x["rain7"] = rain.reindex(x.date).to_numpy()
    x = x[x.stress.between(0, 1) & x.rain7.notna()].copy()
    x["rain_bin"] = pd.cut(x.rain7, [-1, 5, 20, 40, 80, np.inf], right=False, labels=False)
    x["stress_bin"] = pd.cut(x.stress, [-.00001, .25, .5, .75, 1.00001], right=False, labels=False)
    x["wait"] = x.irrigation.eq(0)
    cells = x.groupby(["rain_bin", "stress_bin"]).wait.agg(["size", "mean"]).reset_index()
    cells["method"] = method
    cells["stress_field"] = field
    tables.append(cells)
    shown = cells[cells["size"] >= 10]
    z = shown.pivot(index="rain_bin", columns="stress_bin", values="mean").reindex(index=range(5), columns=range(4))
    ax.set_facecolor("#dedede")
    im = ax.imshow(z, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=1)
    for r in shown.itertuples():
        ax.text(r.stress_bin, r.rain_bin, str(r.size), ha="center", va="center",
                color="black" if r.mean > .6 else "white", fontsize=7)
    ax.set(title=method, xlabel="Prior-day " + ("SWFAC" if method == "R3" else "WSPD"),
           xticks=range(4), xticklabels=["0–.25", ".25–.5", ".5–.75", ".75–1"],
           yticks=range(5), yticklabels=["0–<5", "5–<20", "20–<40", "40–<80", "≥80"])
    print(method, len(x), len(shown), shown["mean"].min(), shown["mean"].max())
axes[0].set_ylabel("Observed rainfall in prior 7 days (mm)")
fig.colorbar(im, ax=axes, label="Fraction of days with zero irrigation")
for ext in ("png", "pdf", "svg"):
    fig.savefig(out / f"decision_landscapes.{ext}", dpi=250)
pd.concat(tables).to_csv(out / "cells.csv", index=False)



