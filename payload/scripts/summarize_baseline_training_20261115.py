import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

root = Path("experiments")
out = Path("results/r3_baseline_comparison_20261115")
runs = {
    "PPO": "five_site_literature_maskableppo/runs",
    "SAC": "five_site_literature_sac/runs",
    "A2C": "five_site_masked_a2c_8seed/runs",
    "R3": "five_site_masked_r3/runs/r3",
    "DQN": "yc_literature_dqn/runs",
}
curves, audit = [], []
for method, folder in runs.items():
    for pointer in sorted((root / folder).glob("*/*/latest.json")):
        site, seed = pointer.parent.parent.name, int(pointer.parent.name)
        latest = json.loads(pointer.read_text(encoding="utf-8-sig"))
        if latest["step"] != (100000 if method in ("SAC", "DQN") else 100080):
            continue
        segments = {}
        for actions in pointer.parent.glob("*/actions.jsonl"):
            seasons = actions.with_name("seasons.json")
            if not seasons.exists():
                continue
            with actions.open(encoding="utf-8-sig") as stream:
                first = stream.readline()
            if not first:
                continue
            step = json.loads(first).get("step")
            if step is not None:
                segments.setdefault(step, []).append(seasons)
        expected = [*range(1, 97921, 2880)]
        missing = [step for step in expected if len(segments.get(step, [])) != 1]
        audit.append(dict(method=method, site=site, seed=seed, excluded_segments=str(missing)))
        if missing:
            continue
        episode = 0
        for step in expected:
            source = segments[step][0]
            for record in json.loads(source.read_text(encoding="utf-8-sig")):
                episode += 1
                curves.append(dict(method=method, site=site, seed=seed, episode=episode,
                                   episode_return=record["reward"], source=str(source)))
pd.DataFrame(audit).to_csv(out / "training_coverage.csv", index=False)
data = pd.DataFrame(curves)
if data.empty:
    raise SystemExit("No unambiguous training histories")
keys = ["method", "site", "seed"]
budget = data.groupby(keys).size().min()
data = data[data.episode.le(budget)].copy()
data["rolling_100"] = data.groupby(keys).episode_return.transform(lambda s: s.rolling(100).mean())
data.to_csv(out / "fig3_training_returns.csv", index=False)
rows = []
for (method, site, seed), series in data.groupby(keys):
    rolling = series.dropna(subset=["rolling_100"]).set_index("episode").rolling_100
    if rolling.empty:
        continue
    final = rolling.iloc[-1]
    reached = rolling[rolling.ge(.95 * final)]
    rows.append(dict(method=method, site=site, seed=seed, budget=budget,
                     final_return=final, best_return=rolling.max(),
                     first_95pct_episode=reached.index.min()))
table = pd.DataFrame(rows)
table.to_csv(out / "table4_training_by_seed.csv", index=False)
if not table.empty:
    table[table.site.eq("YC") & table.seed.eq(1)].to_csv(out / "table4_matched_YC_seed1.csv", index=False)
    fields = ["final_return", "best_return", "first_95pct_episode"]
    by_site = table.groupby(["method", "site"])[fields].agg(["mean", "std", "count"])
    by_site.to_csv(out / "table4_training_by_site.csv")
    by_site.groupby(level="method").mean().to_csv(out / "table4_training_overview.csv")
colors = dict(PPO="#0072B2", DQN="#D55E00", SAC="#CC79A7", A2C="#555555", R3="#009E73")
fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True)
for ax, (site, subset) in zip(axes.flat, data.groupby("site")):
    for method, series in subset.groupby("method"):
        means = series.groupby("episode").rolling_100.mean()
        ax.plot(means.index, means, color=colors[method], label=method)
    ax.set(title=site, xlabel="Completed training episode", ylabel="100-episode mean return")
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
# Use the five sites and three seeds shared by these four methods.
shared_sites = ["FQ", "HL", "LC", "SY", "YC"]
shared_methods = ["A2C", "PPO", "R3", "SAC"]
shared = data[data.site.isin(shared_sites) & data.method.isin(shared_methods)
              & data.seed.isin([0, 1, 2])]
assert shared.groupby(["method", "episode"]).size().eq(15).all()
pooled = shared.groupby(["method", "episode"], as_index=False).rolling_100.mean()
pooled.to_csv(out / "fig3_common_sites_returns.csv", index=False)
ax = axes.flat[-1]
for method, series in pooled.groupby("method"):
    ax.plot(series.episode, series.rolling_100, color=colors[method], label=method)
ax.set(title="Five-site mean", xlabel="Completed training episode",
       ylabel="100-episode mean return")
ax.legend(frameon=False, ncol=2)
ax.grid(alpha=.2)
fig.tight_layout()
fig.savefig(out / "fig3_training_returns_r3_five_sites.png", dpi=160)
plt.close(fig)


