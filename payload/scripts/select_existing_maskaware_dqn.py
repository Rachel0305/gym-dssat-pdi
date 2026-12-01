from pathlib import Path
import pandas as pd

old=Path("benchmark_results/029_04_maskableppo_vs_maskaware_dqn_evidence")
anchor=Path("benchmark_results/029_02_five_site_stage_mask_aware_dqn")
out=Path("results/five_site_selected_policy_comparison/existing_maskaware_dqn")
out.mkdir(exist_ok=True)
source=old/"029_04_dqn_all_17_year_seed_results.csv"
d=pd.read_csv(source,keep_default_na=False)
d["model"]=[Path(p or anchor/s/f"seed{k}"/f"checkpoint_{c:06d}.pt").as_posix() for s,k,c,p in
            zip(d.site,d.seed,d.checkpoint,d.source_model)]
assert d.model.map(lambda p: Path(p).is_file()).all()
d["score"]=.158*d.final_gwad-1.1*d.irrigation_total-.79*d.fertilizer_total
rank=d.groupby(["site","seed","checkpoint","model"],as_index=False).agg(
    seasons=("year","nunique"),years=("year",lambda x:",".join(map(str,sorted(x)))),
    yield_kg_ha=("final_gwad","mean"),irrigation_mm=("irrigation_total","mean"),
    nitrogen_kg_ha=("fertilizer_total","mean"),score=("score","mean"))
parts=[]
for _,g in rank.groupby("site"):
    assert g.years.nunique()==1 and len(g)==3
    g=g.copy()
    g["balance"]=.5*g.yield_kg_ha.rank(pct=True)+.25*g.irrigation_mm.rank(pct=True,ascending=False)+.25*g.nitrogen_kg_ha.rank(pct=True,ascending=False)
    g["yield_floor"]=g.yield_kg_ha.ge(.75*g.yield_kg_ha.max())
    parts.append(g.sort_values(["yield_floor","balance","score","seed"],ascending=[False,False,False,True]))
rank=pd.concat(parts)
rank.to_csv(out/"candidate_ranking.csv",index=False)
chosen=rank.drop_duplicates("site")
chosen.to_csv(out/"selected_existing_dqn.csv",index=False)
d.merge(chosen[["site","seed","checkpoint"]],on=["site","seed","checkpoint"]).to_csv(out/"selected_existing_dqn_seasons.csv",index=False)
p=old/"dqn_daily_package"/"029_04_dqn_representative_registry.csv"
registry=pd.read_csv(p)
registry.merge(chosen[["site","seed","checkpoint"]],on=["site","seed","checkpoint"]).to_csv(out/"matching_daily_coverage.csv",index=False)
print(chosen.drop(columns="model").to_string(index=False))

