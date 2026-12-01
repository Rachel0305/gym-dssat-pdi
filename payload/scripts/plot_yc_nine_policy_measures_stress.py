from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

root = Path("results")
out = root / "yc_five_algorithm_decision_case_20261115"
archive = root / "r3_baseline_comparison_20261115"
methods = ["PPO", "DQN", "SAC", "A2C", "R3"]
labels = {"null": "Null", "recorded_farmer_template": "Recorded template",
          "dssat_auto_external_n": "DSSAT auto + external N",
          "official_extension_expert": "Official expert"}
inputs = {"rainfall_mm": "rain", "irrigation_executed_mm": "irrigation",
          "nitrogen_executed_kg_ha": "nitrogen", "water_stress_index_wspd": "water_stress",
          "nitrogen_stress_index_nstd": "nitrogen_stress"}
raw_names = {"rain": "rainfall_mm", "safe_action_amir": "irrigation_executed_mm",
             "safe_action_anfer": "nitrogen_executed_kg_ha", "swfac": "water_stress_index_wspd",
             "nstres": "nitrogen_stress_index_nstd"}
season = pd.read_csv(archive / "table5_policy_seasons.csv")
r3 = pd.read_csv(archive / "r3_seasons.csv")
r3 = r3[r3.scenario.eq("rl_candidate")].assign(site=lambda x: x.site.str[:-1])
coverage = pd.concat([season[season.method.ne("R3")], r3], ignore_index=True)
coverage = coverage[coverage.year.between(2014, 2023)]
counts = coverage.groupby(["site", "seed", "method"]).year.nunique().unstack(fill_value=0)
counts["eligible_five_algorithms"] = counts[methods].eq(10).all(axis=1)
counts.to_csv(out / "site_seed_coverage.csv")
assert counts.index[counts.eligible_five_algorithms].tolist() == [("YC", 1)]

year = int(pd.read_csv(out / "year_ranking.csv").iloc[0].year)
daily = pd.read_csv(out / "daily_measures.csv")
daily = daily[daily.year.eq(year)]
reference = root / "joint_ppo_daily_five_scenario_seed0-3_20261106/YC/seed_00/tables/YC_five_scenario_daily.csv"
baselines = pd.read_csv(reference, keep_default_na=False)
baselines = baselines[baselines.year.eq(year)]
frames = []
for method in methods + list(labels):
    if method in methods:
        path = Path(daily.loc[daily.method.eq(method), "source"].iloc[0])
        data = pd.read_csv(path)
        if method in ("R3", "DQN"):
            data = data.rename(columns=raw_names)
        else:
            data = data[data.scenario.eq("rl_candidate")]
    else:
        path = reference
        data = baselines[baselines.scenario.eq(method)]
    fields = data[["date", *inputs]].rename(columns=inputs).copy()
    for field in inputs.values():
        fields[field] = pd.to_numeric(fields[field], errors="raise")
    fields["date"] = pd.to_datetime(fields.date, format="mixed")
    grouped = fields.groupby("date")
    assert grouped.rain.nunique().le(1).all()
    values = grouped.agg(rain=("rain", "last"), irrigation=("irrigation", "sum"),
                         nitrogen=("nitrogen", "sum"), water_stress=("water_stress", "last"),
                         nitrogen_stress=("nitrogen_stress", "last"))
    if method in methods:
        expected = daily[daily.method.eq(method)]
        for action in ["irrigation", "nitrogen"]:
            assert abs(values[action].sum()-expected[action].sum()) < .11
    frames.append(values.reset_index().assign(policy=method, source=path.as_posix(),
        stress_source="SWFAC/NSTRES" if method in ("R3", "DQN") else "WSPD/NSTD"))
case = pd.concat(frames, ignore_index=True)
assert case.groupby("date").rain.nunique().le(1).all()
case.to_csv(out / f"YC_{year}_nine_policy_daily.csv", index=False)
rain = case.groupby("date").rain.first()
fig, axes = plt.subplots(9, 2, figsize=(14, 15), sharex=True, sharey="col",
                         gridspec_kw={"width_ratios": [1.2, 1]})
for i, (policy, (ax, stress)) in enumerate(zip(methods + list(labels), axes)):
    rows = case[case.policy.eq(policy)]
    rain_plot = ax.bar(rain.index, rain, color="#C4DCE9", label="Rainfall")
    irrigation = rows[rows.irrigation.gt(0)]
    irrigation_plot = ax.vlines(irrigation.date, 0, irrigation.irrigation, color="#B43D31", lw=2)
    right = ax.twinx()
    nitrogen = rows[rows.nitrogen.gt(0)]
    nitrogen_plot = right.vlines(nitrogen.date, 0, nitrogen.nitrogen, color="#50722D", lw=2)
    right.set_ylim(0, case.nitrogen.max()*1.12)
    right.set_ylabel("N (kg/ha)")
    ax.set_ylabel("Water (mm)")
    ax.set_title(f"({chr(97+i)}) {labels.get(policy, policy)}", loc="left", fontsize=10)
    water, = stress.plot(rows.date, rows.water_stress, color="#15668B", lw=1.4)
    nstress, = stress.plot(rows.date, rows.nitrogen_stress, color="#80548E", lw=1.4)
    stress.set_ylabel("Stress index")
    stress.set_title(rows.stress_source.iloc[0], loc="left", fontsize=8)
    for panel in (ax, stress):
        panel.grid(axis="y", alpha=.18)
axes[-1, 1].set_ylim(-.025, 1.025)
fig.suptitle(f"YC {year} · learned policies (seed 1) and four reference scenarios", y=.992)
fig.legend([rain_plot, irrigation_plot, nitrogen_plot, water, nstress],
           ["Rainfall", "Irrigation", "N applied", "Water stress", "N stress"],
           loc="upper center", bbox_to_anchor=(.5,.977), ncol=5, frameon=False)
fig.autofmt_xdate()
fig.tight_layout(rect=(0,0,1,.95))
path = out / f"YC_{year}_nine_policy_measures_stress.png"
fig.savefig(path,dpi=150)
plt.close(fig)
with Image.open(path) as image:
    image.verify()
print(counts.to_string())
