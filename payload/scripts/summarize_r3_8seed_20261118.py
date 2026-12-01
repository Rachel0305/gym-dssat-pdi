from pathlib import Path
import json
import pandas as pd

root = Path(__file__).resolve().parents[1]
out = root / "results/r3_baseline_comparison_20261115"
runs = root / "experiments/five_site_masked_r3/runs/r3"
sites = ("YC", "LC", "FQ", "SY", "HL")
years = set(range(2014, 2024))
parts = []
for site in sites:
    for seed in range(8):
        run = runs / site / str(seed)
        assert (run / "complete.json").is_file(), run
        pointer = json.loads((run / "latest.json").read_text(encoding="utf-8-sig"))
        assert pointer["step"] == 100080, run
        source = run / pointer["folder"] / "validation.csv"
        data = pd.read_csv(source)
        assert data.run_status.eq("ok").all() and len(data) == 10, source
        data = data.rename(columns={"final_grnwt": "yield_kg_ha",
                                    "total_irrigation": "irrigation_mm",
                                    "total_n": "nitrogen_kg_ha"})
        parts.append(data.assign(method="R3", site=site, seed=seed,
                                 source=source.relative_to(root).as_posix()))

policy = pd.read_csv(out / "table5_policy_seasons.csv")
parts.append(policy[policy.method.isin(["PPO", "A2C"])])
reference = pd.read_csv(out / "table5_reference_policy_seasons.csv")
labels = {"official_extension_expert": "Expert", "recorded_farmer_template": "Farmer",
          "dssat_auto_external_n": "Auto"}
parts.append(reference[reference.scenario.isin(labels)].assign(
    method=lambda d: d.scenario.map(labels), source="table5_reference_policy_seasons.csv"))
metrics = ["yield_kg_ha", "irrigation_mm", "nitrogen_kg_ha", "score",
           "PFP_N", "ETCP_mm", "WP_ET_kg_m3"]
annual = pd.concat(parts, ignore_index=True)
annual["site"] = annual.site.str.removesuffix("A")
annual["score"] = .158 * annual.yield_kg_ha - 1.1 * annual.irrigation_mm - .79 * annual.nitrogen_kg_ha
annual["PFP_N"] = annual.yield_kg_ha / annual.nitrogen_kg_ha.where(annual.nitrogen_kg_ha.gt(0))
keys = ["site", "method", "seed"]
for key, group in annual.groupby(keys):
    assert len(group) == 10 and set(group.year) == years, (key, group.year.tolist())
assert set(zip(annual.site, annual.method)) == {
    (site, method) for site in sites for method in ["R3", "PPO", "A2C", *labels.values()]}
assert len(annual[annual.method.eq("R3")]) == 400
annual[[*keys, "year", *metrics, "source"]].to_csv(out / "r3_8seed_comparison_annual.csv", index=False)
grouped = annual.groupby(keys)
means = grouped[metrics].mean()
counts = grouped[metrics].count().add_suffix("_valid_years")
means.join(counts).round(6).to_csv(out / "r3_8seed_comparison_by_seed.csv")
summary = means.groupby(["site", "method"]).mean()
summary["seeds"] = means.groupby(["site", "method"]).size()
summary.round(6).to_csv(out / "r3_8seed_comparison_by_site.csv")
print(summary["seeds"].unstack().to_string())
