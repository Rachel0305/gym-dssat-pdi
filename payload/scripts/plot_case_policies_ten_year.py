from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

root=Path("results/five_site_selected_policy_comparison")
out=root/"case_policies_ten_year"
out.mkdir(exist_ok=True)
case=pd.read_csv(root/"representative_year_policy_features.csv")
sac=pd.read_csv(root/"sac_case_selection/sac_selected.csv").assign(method="SAC")
keys=["site","method","seed","step"]
chosen=pd.concat([case.loc[case.method.ne("SAC"),keys],sac[keys]],ignore_index=True)
assert len(chosen)==21 and not chosen.duplicated(["site","method"]).any()
labels={"yield_kg_ha":"Grain yield (kg/ha)","irrigation_mm":"Irrigation (mm)",
        "nitrogen_mm":"", "nitrogen_kg_ha":"N applied (kg/ha)",
        "WP_ET_kg_m3":"WP_ET (kg/m³)","PFP_N_kg_kg":"PFP_N (kg/kg)"}
del labels["nitrogen_mm"]
rows=[]
for r in chosen.itertuples():
    d=pd.read_csv(root/"replays"/r.site/r.method/f"{r.step}_{r.seed}"/"seasons.csv")
    assert set(d.year)==set(range(2014,2024)) and len(d)==10
    assert d[["yield_kg_ha","irrigation_mm","nitrogen_kg_ha","WP_ET_kg_m3"]].notna().all().all()
    rows.append(dict(site=r.site,method=r.method,seed=r.seed,step=r.step,
                     **d[list(labels)].mean().to_dict(),PFP_N_valid_seasons=d.PFP_N_kg_kg.count()))
new=pd.DataFrame(rows)
new.to_csv(out/"ten_year_metrics.csv",index=False)
old=pd.read_csv(root/"ten_year_selected_metrics.csv")
compare=new.merge(old,on=["site","method"],suffixes=("_case","_previous"),validate="one_to_one")
for f in labels:
    compare[f+"_delta"]=compare[f+"_case"]-compare[f+"_previous"]
compare.to_csv(out/"comparison_with_previous.csv",index=False)
sites=["FQ","HL","LC","SY","YC"]
colors=dict(PPO="#0072B2",DQN="#D55E00",SAC="#CC79A7",A2C="#555555",R3="#009E73")
fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True)
for ax,(field,title) in zip(axes.flat,labels.items()):
    for met,color in colors.items():
        d=new[new.method.eq(met)].set_index("site").reindex(sites)
        ax.plot(range(5),d[field],marker="o",ms=4,lw=1.6,color=color,label=met)
    ax.set(xticks=range(5),xticklabels=sites,ylabel=title)
    ax.tick_params(labelbottom=True)
    ax.grid(axis="y",alpha=.2)
axes.flat[-1].axis("off")
axes.flat[-1].text(.05,.65,"2014–2023 season means\nDQN coverage: YC\nPFP_N uses seasons with applied N",transform=axes.flat[-1].transAxes)
fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="upper center",ncol=5,frameon=False)
fig.tight_layout(rect=(0,0,1,.94))
file=out/"five_site_case_policies_ten_year_lines.png"
fig.savefig(file,dpi=160)
plt.close(fig)
with Image.open(file) as image:
    image.verify()
changed=compare[(compare.seed_case!=compare.seed_previous)|(compare.step_case!=compare.step_previous)]
print(changed[["site","method",*[f+"_delta" for f in labels]]].round(3).to_string(index=False))
