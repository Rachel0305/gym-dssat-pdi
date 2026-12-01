from pathlib import Path
import json
import pandas as pd

out = Path("results/r3_baseline_comparison_20261115")
sources = [
    Path("results/literature_ppo_sac_five_scenario/all_seasons_with_efficiency.csv"),
    Path("experiments/five_site_masked_a2c_8seed/five_scenario/all_seasons_with_efficiency.csv"),
    out / "r3_seasons.csv",
]
parts = []
for path in sources:
    data = pd.read_csv(path, keep_default_na=False)
    data = data[data.scenario.eq("rl_candidate")].copy()
    data["source"] = path.as_posix()
    if "WP_ET_kg_m3" in data:
        data["WP_ET_kg_m3"] = pd.to_numeric(data.WP_ET_kg_m3, errors="coerce")
    data["site"] = data.site.str.removesuffix("A")
    data["PFP_N"] = data.yield_kg_ha / data.nitrogen_kg_ha.where(data.nitrogen_kg_ha.gt(0))
    parts.append(data)
dqn_path = Path("experiments/yc_literature_dqn/runs/YC/1")
pointer = json.loads((dqn_path / "latest.json").read_text(encoding="utf-8-sig"))
dqn_path = dqn_path / pointer["folder"] / "validation.csv"
dqn = pd.read_csv(dqn_path)
dqn = dqn[dqn.run_status.eq("ok")].rename(columns={
    "station_code": "site", "final_grnwt": "yield_kg_ha",
    "total_irrigation": "irrigation_mm", "total_n": "nitrogen_kg_ha",
})
dqn["method"] = "DQN"
dqn["site"] = dqn.site.str.removesuffix("A")
dqn["scenario"] = "rl_candidate"
dqn["score"] = .158 * dqn.yield_kg_ha - 1.1 * dqn.irrigation_mm - .79 * dqn.nitrogen_kg_ha
dqn["source"] = dqn_path.as_posix()
parts.append(dqn[parts[0].columns.intersection(dqn.columns)].assign(
    PFP_N=dqn.yield_kg_ha / dqn.nitrogen_kg_ha.where(dqn.nitrogen_kg_ha.gt(0))))
seasons = pd.concat(parts, ignore_index=True)
assert not seasons.duplicated(["method", "site", "year", "seed"]).any()
metrics = ["yield_kg_ha", "irrigation_mm", "nitrogen_kg_ha", "score", "PFP_N", "WP_ET_kg_m3"]
keys = ["method", "site", "year"]
yearly = seasons.groupby(keys)[metrics].mean()
by_site = yearly.groupby(["method", "site"])[metrics].mean()
counts = seasons.groupby(["method", "site"]).agg(
    seeds=("seed", "nunique"), years=("year", "nunique"), records=("year", "size")
)
seasons.to_csv(out / "table5_policy_seasons.csv", index=False)
by_site.join(counts).to_csv(out / "table5_policy_by_site.csv")
across = by_site.groupby("method")[metrics].agg(["mean", "std", "count"])
across.to_csv(out / "table5_policy_across_available_sites.csv")
matched = seasons[seasons.site.eq("YC") & seasons.seed.eq(1)]
assert matched.groupby("method").year.nunique().eq(10).all()
matched.groupby("method")[metrics].mean().to_csv(out / "table5_matched_YC_seed1.csv")
baselines = pd.read_csv(sources[0], keep_default_na=False)
baselines = baselines[baselines.method.eq("PPO") & baselines.seed.eq(0)
                      & baselines.scenario.ne("rl_candidate")].copy()
baselines["PFP_N"] = baselines.yield_kg_ha / baselines.nitrogen_kg_ha.where(baselines.nitrogen_kg_ha.gt(0))
baselines["WP_ET_kg_m3"] = pd.to_numeric(baselines.WP_ET_kg_m3, errors="coerce")
assert not baselines.duplicated(["scenario", "site", "year"]).any()
baselines.to_csv(out / "table5_reference_policy_seasons.csv", index=False)
baselines.groupby(["scenario", "site"])[metrics].mean().groupby(level="scenario").agg(
    ["mean", "std", "count"]).to_csv(out / "table5_reference_policies.csv")
print(counts.to_string())


