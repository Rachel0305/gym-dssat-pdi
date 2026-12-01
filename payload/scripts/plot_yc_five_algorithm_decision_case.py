import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

root = Path("results")
base = root / "r3_baseline_comparison_20261115"
out = root / "yc_five_algorithm_decision_case_20261115"
out.mkdir(exist_ok=True)
methods = ["PPO", "DQN", "SAC", "A2C", "R3"]
seasons = pd.read_csv(base / "table5_policy_seasons.csv")
seasons = seasons[seasons.site.eq("YC") & seasons.seed.eq(1)]
index = pd.read_csv(base / "r3_figure_index.csv")
index = index[index.site.eq("YCA") & index.seed.eq(1)].set_index("year")
dqn = Path("experiments/yc_literature_dqn/runs/YC/1")
dqn /= json.loads((dqn / "latest.json").read_text(encoding="utf-8-sig"))["folder"]
daily, features = [], []
for year in range(2014, 2024):
    for method in methods:
        if method in ("DQN", "R3"):
            path = Path(index.loc[year, "source"]) if method == "R3" else next(dqn.glob(f"daily_outputs/*/*_{year}_seed1_*daily.csv"))
            raw = pd.read_csv(path).rename(columns={"rain":"rainfall_mm", "safe_action_amir":"irrigation_executed_mm", "safe_action_anfer":"nitrogen_executed_kg_ha"})
        else:
            folder = root / "literature_ppo_sac_five_scenario"
            if method == "A2C":
                folder = Path("experiments/five_site_masked_a2c_8seed/five_scenario")
            path = folder / method / "YC/seed_01/tables" / f"YC_{year}_five_scenario_daily.csv"
            raw = pd.read_csv(path)
            raw = raw[raw.scenario.eq("rl_candidate")]
        date = pd.to_datetime(raw.date, format="mixed")
        rows = raw.assign(date=date).groupby("date").agg(
            rain=("rainfall_mm", "last"), irrigation=("irrigation_executed_mm", "sum"),
            nitrogen=("nitrogen_executed_kg_ha", "sum"))
        assert not rows.empty
        expected = seasons[seasons.method.eq(method) & seasons.year.eq(year)].iloc[0]
        assert np.allclose(rows[["irrigation", "nitrogen"]].sum().to_numpy(float),
                           [expected.irrigation_mm, expected.nitrogen_kg_ha], atol=.11)
        row = dict(method=method, year=year)
        days = (rows.index - rows.index.min()).days + 1
        for field in ["irrigation", "nitrogen"]:
            values = rows[field]
            events = values.gt(0)
            total = values.sum()
            row.update({f"{field}_total":total, f"{field}_events":events.sum(),
                        f"{field}_first":days[events][0] if events.any() else 0,
                        f"{field}_early_share":values[days <= 10].sum()/total if total else 0})
        features.append(row)
        daily.append(rows.reset_index().assign(method=method, year=year, source=path.as_posix()))
daily = pd.concat(daily)
assert daily.groupby(["year", "date"]).rain.nunique().le(1).all()
features = pd.DataFrame(features)
scores = []
for method, rows in features.groupby("method"):
    values = rows.drop(columns=["method", "year"])
    spread = values.max()-values.min()
    active = spread.gt(0)
    distance = ((values.loc[:,active]-values.loc[:,active].median()).abs()/spread[active]).mean(axis=1)
    scores.append(rows[["year","method"]].assign(distance=distance.fillna(0)))
ranking = pd.concat(scores).pivot(index="year", columns="method", values="distance")
ranking["mean_distance"] = ranking.mean(axis=1)
ranking = ranking.reset_index()
ranking["requested_2023"] = ranking.year.eq(2023)
ranking = ranking.sort_values(["mean_distance", "requested_2023", "year"], ascending=[True, False, True])
year = int(ranking.year.iloc[0])
ranking.to_csv(out/"year_ranking.csv", index=False)
features.to_csv(out/"decision_features.csv",index=False)
daily.to_csv(out/"daily_measures.csv", index=False)
fields = {"yield_kg_ha":"Yield (kg/ha)", "irrigation_mm":"Irrigation (mm)", "nitrogen_kg_ha":"N applied (kg/ha)", "WP_ET_kg_m3":"WP_ET (kg/m³)", "PFP_N":"PFP_N (kg/kg)"}
agg = seasons.groupby("method")[list(fields)].agg(["mean","count"]).reindex(methods)
agg.to_csv(out/"ten_year_metrics.csv")
fig, axes = plt.subplots(1,5,figsize=(15,3.8))
for ax,(field,label) in zip(axes,fields.items()):
    vals=agg[field]["mean"]
    ax.bar(methods,vals,color="#356A87")
    for i,method in enumerate(methods):
        if pd.isna(vals[method]):
            ax.text(i,.06,"NA",ha="center",transform=ax.get_xaxis_transform())
    ax.set_ylabel(label)
    ax.tick_params(axis="x",rotation=35)
fig.suptitle("YC · 2014–2023 · seed 1")
fig.tight_layout()
fig.savefig(out/"ten_year_metrics.png",dpi=160)
plt.close(fig)
case=daily[daily.year.eq(year)]
rain=case.groupby("date").rain.first()
fig,axes=plt.subplots(5,1,figsize=(11,9),sharex=True,sharey=True)
for ax,method in zip(axes,methods):
    rows=case[case.method.eq(method)]
    ax.bar(rain.index,rain,color="#B7D7EA",label="Rain")
    ax.vlines(rows.date,0,rows.irrigation,color="#B93D37",lw=1.8,label="Irrigation")
    right=ax.twinx()
    right.vlines(rows.date,0,rows.nitrogen,color="#627D3D",lw=1.8,label="Nitrogen")
    right.set_ylim(0,max(1,case.nitrogen.max())*1.12)
    ax.set_ylabel("Water (mm)")
    right.set_ylabel("N (kg/ha)")
    ax.set_title(f"{method}  |  I {rows.irrigation.sum():g} mm  |  N {rows.nitrogen.sum():g} kg/ha",loc="left",fontsize=10)
handles,labels=axes[0].get_legend_handles_labels()
h,l=fig.axes[5].get_legend_handles_labels()
fig.legend(handles+h,labels+l,loc="upper center",bbox_to_anchor=(.5,.959),ncol=3,frameon=False)
fig.suptitle(f"YC {year} · seed 1")
fig.autofmt_xdate()
fig.tight_layout(rect=(0,0,1,.93))
fig.savefig(out/f"YC_{year}_daily_measures.png",dpi=160)
plt.close(fig)
for path in out.glob("*.png"):
    with Image.open(path) as im:
        im.verify()
print(ranking.to_string(index=False))

