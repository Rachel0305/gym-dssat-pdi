from pathlib import Path
import pandas as pd

out = Path("results/r3_baseline_comparison_20261115")
labels = {"rl_candidate": "R3", "official_extension_expert": "Expert",
          "recorded_farmer_template": "Farmer", "dssat_auto_external_n": "Auto"}
metrics = ["yield_kg_ha", "irrigation_mm", "nitrogen_kg_ha", "score",
           "PFP_N", "ETCP_mm", "WP_ET_kg_m3"]
parts = []
for path in sorted((out / "R3").glob("*/*metrics_corrected.csv")):
    data = pd.read_csv(path, keep_default_na=False)
    data = data[data.scenario.isin(labels) & (data.scenario.eq("rl_candidate") | data.seed.eq(0))]
    parts.append(data.assign(method=data.scenario.map(labels), source=path.as_posix()))
policy = pd.read_csv(out / "table5_policy_seasons.csv")
policy = policy[policy.method.isin(["PPO", "A2C"])]
replace = policy.site.eq("FQ") & policy.year.eq(2018)
for row in policy.loc[replace].itertuples():
    path = out / f"etcp_replay_20261118/replays/FQ/{row.method}/100080_{row.seed}/seasons.csv"
    exact = pd.read_csv(path)
    assert len(exact) == 1 and exact.year.iloc[0] == 2018
    assert exact.yield_kg_ha.iloc[0] > 0 and exact.ETCP_mm.iloc[0] > 0
    parts.append(exact.assign(source=path.as_posix()))
parts.append(policy.loc[~replace])
annual = pd.concat(parts, ignore_index=True)
annual["site"] = annual.site.str.removesuffix("A")
annual["score"] = .158 * annual.yield_kg_ha - 1.1 * annual.irrigation_mm - .79 * annual.nitrogen_kg_ha
annual["PFP_N"] = annual.yield_kg_ha / annual.nitrogen_kg_ha.where(annual.nitrogen_kg_ha.gt(0))
keys = ["site", "method", "seed"]
annual = annual[[*keys, "year", *metrics, "source"]].sort_values([*keys, "year"])
assert len(annual) == 1100 and not annual.duplicated([*keys, "year"]).any()
for key, group in annual.groupby(keys):
    assert set(group.year) == set(range(2014, 2024)), key
assert annual[["ETCP_mm", "WP_ET_kg_m3"]].notna().all().all()
grouped = annual.groupby(keys)
means = grouped[metrics].mean()
summary = means.groupby(["site", "method"]).mean()
summary["seeds"] = means.groupby(["site", "method"]).size()
for name, frame, index in [
    ("annual", annual, False),
    ("by_seed", means.join(grouped[metrics].count().add_suffix("_valid_years")), True),
    ("by_site", summary, True),
]:
    frame.round(6).to_csv(out / f"r3_8seed_comparison_corrected_{name}.csv", index=index)
print(summary["seeds"].unstack().to_string())
