from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

root=Path("results/five_site_selected_policy_comparison")
out=root/"annual_site_panels_multiseed_expert_gray"
out.mkdir(exist_ok=True)
previous=root/"annual_site_panels_expert_climate"
k=["site","regime","seed","year"]
top=pd.read_csv("results/ppo_top8_expert_paired_2014_2023.csv")
ppo=top.merge(pd.read_csv("results/three_route_results_126_20261027/annual_1200.csv"),on=k,validate="one_to_one")
assert len(ppo)==400 and ppo.groupby(["site","year"]).size().eq(8).all()
ppo=ppo.rename(columns={"grain_yield_kg_ha":"yield_kg_ha","total_irrigation_mm":"irrigation_mm",
                        "total_n_kg_ha":"nitrogen_kg_ha"}).assign(method="PPO Top 8")
sac=pd.read_csv("results/literature_ppo_sac_five_scenario/all_seasons_with_efficiency.csv").query("method=='SAC' and scenario=='rl_candidate'")
a2c=pd.read_csv("experiments/five_site_masked_a2c_8seed/five_scenario/all_seasons_with_efficiency.csv").query("scenario=='rl_candidate' and seed<8")
r3=pd.read_csv("results/r3_baseline_comparison_20261115/r3_seasons.csv",keep_default_na=False)
r3=r3[r3.scenario.eq("rl_candidate")].assign(site=lambda d:d.site.str.removesuffix("A"))
expert=pd.read_csv(previous/"all_sites_annual_metrics.csv").query("method=='Expert'").rename(columns={"PFP_N_kg_kg":"PFP_N"})
closed=root/"multiseed_weather_closed/replays"
r3_corrected=pd.concat([pd.read_csv(f) for f in closed.glob("*/R3/*/seasons.csv")],ignore_index=True)
a2c_corrected=pd.concat([pd.read_csv(f) for f in closed.glob("FQ/A2C/*/seasons.csv")],ignore_index=True)
key=["site","method","seed","year"]
assert len(r3_corrected)==150 and not r3_corrected.duplicated(key).any()
assert len(a2c_corrected)==8 and a2c_corrected.year.eq(2018).all()
r3_check=r3.merge(r3_corrected,on=key,suffixes=("_old","_new"),validate="one_to_one")
r3_check=r3_check[~(r3_check.site.eq("FQ")&r3_check.year.eq(2018))]
for field, tolerance in [("yield_kg_ha",1.1),("irrigation_mm",.11),("nitrogen_kg_ha",.11)]:
    assert (r3_check[field+"_old"]-r3_check[field+"_new"]).abs().le(tolerance).all(),field
others=pd.concat([sac,a2c,r3_corrected],ignore_index=True)
others=others[~(others.site.eq("FQ")&others.year.eq(2018))].copy()
fixed=pd.concat([pd.read_csv(f) for f in (root/"fq2018_sac_three_seeds").glob("replays/FQ/SAC/*/seasons.csv")],ignore_index=True)
assert len(fixed)==3 and set(fixed.seed)=={0,1,2} and fixed.year.eq(2018).all()
others=pd.concat([others,fixed,a2c_corrected,r3_corrected[r3_corrected.site.eq("FQ") & r3_corrected.year.eq(2018)]],ignore_index=True)
cols=["yield_kg_ha","irrigation_mm","nitrogen_kg_ha","WP_ET_kg_m3","PFP_N"]
data=pd.concat([ppo,others,expert],ignore_index=True)
data["PFP_N"]=data.yield_kg_ha/data.nitrogen_kg_ha.where(data.nitrogen_kg_ha.gt(0))
assert not data.duplicated(["site","year","method","regime","seed"]).any()
groups=data.groupby(["site","year","method"])
means=groups[cols].mean().join(groups.size().rename("policies"))
means=means.join(groups[cols].count().add_suffix("_valid"))
means.loc[means.WP_ET_kg_m3_valid.ne(means.policies),"WP_ET_kg_m3"]=float("nan")
means=means.reset_index()
means.to_csv(out/"annual_seed_means.csv",index=False)
data[["site","year","method","regime","seed",*cols]].to_csv(out/"seed_year_inputs.csv",index=False)
climate=pd.read_csv(previous/"all_sites_annual_climate.csv")
climate.to_csv(out/"all_sites_annual_climate.csv",index=False)
labels=["Grain yield (kg/ha)","Irrigation (mm)","N applied (kg/ha)","WP_ET (kg/m³)","PFP_N (kg/kg)"]
styles={"PPO Top 8":("#CC2580","o"),"SAC":("#507C9B","^"),"A2C":("#D6A700","v"),"R3":("#2BAD48","s"),"Expert":("#80868E","*")}
years=list(range(2014,2024))
for site,rows in means.groupby("site"):
 fig,axes=plt.subplots(3,2,figsize=(12,9),sharex=True)
 for ix,(ax,col,label) in enumerate(zip(axes.flat,cols,labels)):
  for method,(color,marker) in styles.items():
   d=rows[rows.method.eq(method)].set_index("year").reindex(years)
   ax.plot(years,d[col],color=color,marker=marker,lw=1.6,ls="--" if method=="Expert" else "-",label="PPO" if method=="PPO Top 8" else method)
   if col=="PFP_N":
    zero_n=d[d["policies"].notna() & d.PFP_N_valid.eq(0)]
    ax.plot(zero_n.index,[-.065]*len(zero_n),transform=ax.get_xaxis_transform(),clip_on=False,
            linestyle="none",marker="x",color=color)
  ax.set_ylabel(label)
  ax.grid(axis="y",alpha=.16)
  ax.text(.02,.96,f"({chr(97+ix)})",transform=ax.transAxes,va="top",fontweight="bold")
 c=climate[climate.site.eq(site)]
 ax=axes.flat[5]
 ax.bar(c.year,c.annual_rainfall_mm,color="#2688B5",alpha=.65,width=.65)
 ax.set_ylabel("Annual rainfall (mm)",color="#2688B5")
 t=ax.twinx()
 t.plot(c.year,c.annual_mean_temperature_c,color="#DF6547",marker="o",lw=1.6)
 t.set_ylabel("Annual mean temperature (°C)",color="#DF6547")
 ax.text(.02,.96,"(f)",transform=ax.transAxes,va="top",fontweight="bold")
 ax.set_xticks([2014,2016,2018,2020,2022,2023])
 fig.suptitle(f"{site} | Annual means across selected policy runs",y=.985)
 fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.955),ncol=5,frameon=False)
 note="PFP_N uses positive-N seeds; crosses below the axis indicate all seeds applied zero N."
 fig.text(.09,.032,note,fontsize=9)
 fig.tight_layout(rect=(0,.07,1,.9))
 path=out/f"{site}_annual_multiseed.png"
 fig.savefig(path,dpi=170)
 plt.close(fig)
 with Image.open(path) as img:
  img.verify()
print(means.groupby("method").policies.agg(["min","max"]))



