import json
from pathlib import Path
import pandas as pd

p=Path("results/five_site_selected_policy_comparison")
source=p/"annual_site_panels_multiseed_expert_gray"
out=source/"comparison_tables"
out.mkdir(exist_ok=True)
a=pd.read_csv(source/"annual_seed_means.csv")
raw=pd.read_csv(source/"seed_year_inputs.csv")
sig=pd.read_csv("results/benefit_reliability_066_20261019/annual_action_signatures_800.csv").drop(columns="dose_only_signature")
ppo=raw.query("method=='PPO Top 8'").merge(sig,on=["site","regime","seed","year"],validate="one_to_one")
assert len(ppo)==400
counts=[]
def add(site,method,year,seq,expected_i,expected_n):
    i=sum(x[0] for x in seq); n=sum(x[1] for x in seq)
    if abs(i-expected_i)>.11 or abs(n-expected_n)>.11:
        return
    counts.append(dict(site=site,method=method,year=year,icount=sum(x[0]>0 for x in seq),
                       ncount=sum(x[1]>0 for x in seq)))
def daily_counts(row,path):
    d=pd.read_csv(path)
    if "scenario" in d:
        d=d[d.scenario.eq("rl_candidate")]
    seq=d.groupby("date")[["irrigation_executed_mm","nitrogen_executed_kg_ha"]].sum().to_numpy()
    add(row.site,row.method,row.year,seq,row.irrigation_mm,row.nitrogen_kg_ha)
for r in ppo.itertuples():
    seq=[x[1:] for x in json.loads(r.signature)]
    add(r.site,r.method,r.year,seq,r.irrigation_mm,r.nitrogen_kg_ha)
for r in raw[raw.method.isin(["SAC","R3","A2C"])].itertuples():
    seed=int(r.seed)
    repo=Path("results/literature_ppo_sac_five_scenario") if r.method=="SAC" else Path("experiments/five_site_masked_a2c_8seed/five_scenario")
    path=repo/r.method/r.site/f"seed_{seed:02d}/tables"/f"{r.site}_{r.year}_five_scenario_daily.csv"
    if r.method=="R3" or (r.method=="A2C" and (r.site,r.year)==("FQ",2018)):
        path=p/"multiseed_weather_closed/replays"/r.site/r.method/f"100080_{seed}"/str(r.year)/"daily.csv"
    if r.method=="SAC" and (r.site,r.year)==("FQ",2018):
        path=p/"fq2018_sac_three_seeds/replays/FQ/SAC"/f"100000_{seed}"/"2018/daily.csv"
    daily_counts(r,path)
by=pd.DataFrame(counts).groupby(["site","method","year"])[["icount","ncount"]].agg(["mean","count"])
by.columns=["_".join(c) for c in by.columns]
a=a.merge(by.reset_index(),on=["site","method","year"],how="left")
for c in ["icount","ncount"]:
    a.loc[a[c+"_count"].ne(a.policies),c+"_mean"]=float("nan")
cols=["icount_mean","irrigation_mm","ncount_mean","nitrogen_kg_ha","yield_kg_ha","WP_ET_kg_m3","PFP_N"]
g=a.groupby(["site","method"])
summary=g[cols].mean().join(g[["icount_mean","ncount_mean","PFP_N"]].count().add_suffix("_years")).reset_index()
for c in ["icount","ncount"]:
    summary.loc[summary[c+"_mean_years"].ne(10),c+"_mean"]=float("nan")
expert=pd.read_csv(p/"policy_comparison_tables/ten_year_comparison.csv").query("method=='Expert'").set_index("site")
for i,r in summary[summary.method.eq("Expert")].iterrows():
    for c in ["icount","ncount"]:
        summary.loc[i,c+"_mean"]=expert.loc[r.site,c]
        summary.loc[i,c+"_mean_years"]=10
summary.method=summary.method.replace({"PPO Top 8":"PPO"})
summary.to_csv(out/"ten_year_multiseed_comparison.csv",index=False,encoding="utf-8-sig")
a.to_csv(out/"annual_counts_audit.csv",index=False,encoding="utf-8-sig")
with (out/"五站多种子十年对照表.md").open("w",encoding="utf-8") as f:
    f.write("逐年先跨种子取均值，再对 2014–2023 年取均值。次数以实际投入日期计数。PFP_N 仅用正施氮种子，全年无定义的年份不参与其十年均值。— 表示无定义或缺完整核对的措施次数。\n\n")
    for site,rows in summary.groupby("site"):
        f.write(f"## {site}\n\n| 策略 | 灌溉次数 | 灌溉量 mm | 施氮次数 | 施氮量 kg/ha | 产量 kg/ha | WP_ET kg/m³ | PFP_N kg/kg |\n|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for method in ["PPO","SAC","A2C","R3","Expert"]:
            r=rows[rows.method.eq(method)].iloc[0]
            f.write("| "+method+" | "+" | ".join("—" if pd.isna(r[c]) else f"{r[c]:,.2f}" for c in cols)+" |\n")
        f.write("\n")
assert len(summary)==25
print(summary[["site","method","icount_mean_years","PFP_N_years"]].to_string(index=False))
