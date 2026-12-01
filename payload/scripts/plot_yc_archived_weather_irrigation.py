from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

root = Path("results/yc_five_algorithm_decision_case_20261115")
out = Path("figures/yc_weather_irrigation_association_20261116")
out.mkdir(exist_ok=False)
df = pd.read_csv(root / "daily_measures.csv", parse_dates=["date"])
methods = ["DQN", "R3", "SAC"]
df = df[df.method.isin(methods)].copy()
assert not df.duplicated(["method", "date"]).any()
assert df.groupby("date").rain.nunique().max() == 1
weather = df.drop_duplicates("date").set_index("date").rain.sort_index().asfreq("D")
past = weather.shift().rolling(3, min_periods=3).sum()
paired = df.pivot(index="date", columns="method", values="irrigation")[methods].dropna()
paired["rain_3d"] = past
paired = paired.dropna()
labels = ["0", ">0–<10", "10–<30", "≥30"]
paired["rain_bin"] = pd.cut(paired.rain_3d, [-1, 0, 9.999999, 29.999999, float("inf")], labels=labels)
long = paired.melt(id_vars="rain_bin", value_vars=methods, var_name="method", value_name="irrigation")
long["irrigated"] = long.irrigation.gt(0)
summary = long.groupby(["method", "rain_bin"], observed=True).agg(
    days=("irrigated", "size"), events=("irrigated", "sum"), mean_mm=("irrigation", "mean")).reset_index()
summary["pct"] = 100 * summary.events / summary.days
summary.to_csv(out / "rain_bin_summary.csv", index=False)
fig, axes = plt.subplots(1, 3, sharey=True, figsize=(9, 3.3), layout="constrained")
ceiling = max(1, summary.pct.max())
for ax, method in zip(axes, methods):
    g = summary[summary.method == method].set_index("rain_bin").loc[labels]
    ax.bar(range(4), g.pct, width=.62, color="#356a85")
    ax.set(title=method, xticks=range(4), xticklabels=labels, ylim=(0, ceiling * 1.23))
    for i, r in enumerate(g.itertuples()):
        ax.text(i, r.pct + ceiling * .035, f"{r.events}/{r.days}", ha="center", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Days irrigated (%)")
fig.supxlabel("Observed rainfall in the previous 3 days (mm)", fontsize=10)
for ext in ["png", "pdf"]:
    fig.savefig(out / f"weather_irrigation.{ext}", dpi=240)
print(summary.to_string(index=False))
