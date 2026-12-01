from pathlib import Path
import pandas as pd
root=Path.cwd()
out=root/"results/literature_ppo_sac_five_scenario"
sac=pd.read_csv(out/"sac_8seed_seasons_corrected_20261119.csv")
sac=sac[sac.scenario.eq("rl_candidate")]
prior=pd.read_csv(root/"results/r3_baseline_comparison_20261115/r3_8seed_comparison_corrected_annual.csv")
data=pd.concat([prior,sac],ignore_index=True)
metrics=["yield_kg_ha","irrigation_mm","nitrogen_kg_ha","score","PFP_N","ETCP_mm","WP_ET_kg_m3"]
data["PFP_N"]=data.yield_kg_ha/data.nitrogen_kg_ha.where(data.nitrogen_kg_ha.gt(0))
keys=["site","method","seed"]
assert len(data)==1500 and not data.duplicated(keys+["year"]).any()
for key,part in data.groupby(keys):
    assert len(part)==10 and set(part.year)==set(range(2014,2024)),key
assert data[["ETCP_mm","WP_ET_kg_m3"]].notna().all().all()
g=data.groupby(keys)
means=g[metrics].mean()
means.join(g[metrics].count().add_suffix("_valid_years")).to_csv(out/"sac_8seed_comparison_by_seed_20261119.csv")
site=means.groupby(["site","method"]).mean()
site["seeds"]=means.groupby(["site","method"]).size()
site.to_csv(out/"sac_8seed_comparison_by_site_20261119.csv")
data[keys+["year"]+metrics].to_csv(out/"sac_8seed_comparison_annual_20261119.csv",index=False)
index=pd.read_csv(out/"sac_8seed_figure_index_20261119.csv")
assert len(index)==400 and index.groupby(["site","seed"]).size().eq(10).all()
assert all((root/p).is_file() for p in index.figure)
print("Validated 400 figures, 40 annual panels, 1500 comparison seasons")

