from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

root=Path("results/five_site_selected_policy_comparison")
source=root/"sac_case_selection"
out=root/"case_year_panels_no_dqn_null"
out.mkdir(exist_ok=True)
selected=pd.read_csv(source/"sac_selected.csv").set_index("site")
labels={"PPO":"PPO","SAC":"SAC","A2C":"A2C","R3":"R3","recorded_farmer_template":"Farmer",
        "dssat_auto_external_n":"DSSAT auto","official_extension_expert":"Expert"}
for site, record in selected.iterrows():
    year=int(record.year)
    data=pd.read_csv(source/f"{site}_{year}_daily.csv",keep_default_na=False,parse_dates=["date"])
    rain=data.groupby("date").rainfall_mm.first()
    data=data[data.policy.isin(labels)].copy()
    assert set(data.policy)==set(labels)
    data.to_csv(out/f"{site}_{year}_daily.csv",index=False)
    fig,axes=plt.subplots(7,1,figsize=(11,11.8),sharex=True,sharey=True)
    max_n=data.nitrogen_executed_kg_ha.max()
    for i,((policy,name),ax) in enumerate(zip(labels.items(),axes)):
        g=data[data.policy.eq(policy)]
        bars=ax.bar(rain.index,rain,color="#c4dce9")
        irrig=g[g.irrigation_executed_mm.gt(0)]
        water=ax.vlines(irrig.date,0,irrig.irrigation_executed_mm,color="#b43d31",lw=1.7)
        nf=ax.twinx()
        fert=g[g.nitrogen_executed_kg_ha.gt(0)]
        nitrogen=nf.vlines(fert.date,0,fert.nitrogen_executed_kg_ha,color="#50722d",lw=1.7)
        nf.set(ylim=(0,max(1,max_n)*1.1),ylabel="N (kg/ha)")
        stress=ax.twinx()
        stress.spines.right.set_position(("outward",45))
        w,=stress.plot(g.date,g.water_stress_index_wspd,color="#15668b",lw=1.2)
        n,=stress.plot(g.date,g.nitrogen_stress_index_nstd,color="#80548e",ls="--",lw=1.2)
        stress.set(ylim=(-.025,1.025),yticks=[0,.5,1],ylabel="Stress")
        ax.set_ylabel("Water (mm)")
        ax.set_title(f"({chr(97+i)}) {name}",loc="left",fontsize=9)
    fig.suptitle(f"{site} · {year}",y=.995)
    fig.legend([bars,water,nitrogen,w,n],["Rainfall","Irrigation","N applied","Water stress","N stress"],
               loc="upper center",bbox_to_anchor=(.5,.978),ncol=5,frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout(rect=(0,0,1,.95))
    path=out/f"{site}_{year}_daily_measures.png"
    fig.savefig(path,dpi=150)
    plt.close(fig)
    with Image.open(path) as image:
        image.verify()
annual=root/"annual_site_panels_zero_n_marked"
assert len(list(annual.glob("*.png")))==5
for path in annual.glob("*.png"):
    with Image.open(path) as image:
        image.verify()
assert pd.read_csv(annual/"all_sites_annual_metrics.csv").equals(
    pd.read_csv(root/"annual_site_panels_corrected_fq2018/all_sites_annual_metrics.csv"))
