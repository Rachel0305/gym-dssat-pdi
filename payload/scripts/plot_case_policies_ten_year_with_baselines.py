from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

out=Path("results/five_site_selected_policy_comparison/case_policies_ten_year")
ref=Path("results/joint_ppo_daily_five_scenario_seed0-3_20261106")
sites=["FQ","HL","LC","SY","YC"]
labels={"yield_kg_ha":"Grain yield (kg/ha)","irrigation_mm":"Irrigation (mm)",
        "nitrogen_kg_ha":"N applied (kg/ha)","WP_ET_kg_m3":"WP_ET (kg/m³)","PFP_N_kg_kg":"PFP_N (kg/kg)"}
baselines={"null":"Null","recorded_farmer_template":"Recorded template",
           "dssat_auto_external_n":"DSSAT auto + external N","official_extension_expert":"Official expert"}
rows=[]
for site in sites:
    path=ref/site/"seed_00"/"tables"/f"{site}_five_scenario_season_summary.csv"
    d=pd.read_csv(path,keep_default_na=False)
    for scenario, label in baselines.items():
        s=d[d.scenario.eq(scenario)&d.year.between(2014,2023)]
        assert len(s)==10 and s.year.nunique()==10
        vals=s[["grain_yield_kg_ha","actual_irrigation_mm","actual_nitrogen_kg_ha","etcp_mm"]].apply(pd.to_numeric,errors="raise")
        y,i,n,et=(vals[c] for c in vals)
        assert et.gt(0).all()
        rows.append(dict(site=site,method=label,yield_kg_ha=y.mean(),irrigation_mm=i.mean(),
                         nitrogen_kg_ha=n.mean(),WP_ET_kg_m3=(y/(10*et)).mean(),
                         PFP_N_kg_kg=(y/n.where(n.gt(0))).mean(),PFP_N_valid_seasons=int(n.gt(0).sum()),
                         source=path.as_posix()))
base=pd.DataFrame(rows)
base.to_csv(out/"ten_year_reference_baselines.csv",index=False)
models=pd.read_csv(out/"ten_year_metrics.csv")
all_data=pd.concat([models,base],ignore_index=True)
assert len(all_data)==41 and not all_data.duplicated(["site","method"]).any()
all_data.to_csv(out/"ten_year_metrics_with_baselines.csv",index=False)
colors=dict(PPO="#0072B2",DQN="#D55E00",SAC="#CC79A7",A2C="#444444",R3="#009E73")
references=dict(zip(baselines.values(),["#6B7280","#AA634B","#987C1C","#7654A0"]))
fig,axes=plt.subplots(2,3,figsize=(14,7.6),sharex=True)
for idx,(ax,(field,title)) in enumerate(zip(axes.flat,labels.items())):
    for method,color in {**colors,**references}.items():
        d=all_data[all_data.method.eq(method)].set_index("site").reindex(sites)
        ax.plot(range(5),d[field],marker="s" if method in references else "o",ms=4,
                ls="--" if method in references else "-",lw=1.4,color=color,label=method)
    ax.set(xticks=range(5),xticklabels=sites,ylabel=title)
    ax.tick_params(labelbottom=True)
    ax.grid(axis="y",alpha=.18)
    ax.text(.02,.97,f"({chr(97+idx)})",transform=ax.transAxes,va="top",fontweight="bold")
axes.flat[-1].axis("off")
axes.flat[-1].text(.04,.68,"2014–2023 season means\nDQN coverage: YC\nPFP_N uses seasons with applied N",transform=axes.flat[-1].transAxes)
fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="upper center",ncol=5,frameon=False)
fig.tight_layout(rect=(0,0,1,.91))
file=out/"five_site_case_policies_ten_year_with_baselines.png"
fig.savefig(file,dpi=170)
plt.close(fig)
with Image.open(file) as im:
    im.verify()
