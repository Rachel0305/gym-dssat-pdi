from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root=Path(__file__).resolve().parents[1]
out=root/"results/seed_sensitivity_ppo_top8_20261120"
a=pd.read_csv(out/"seed_metrics.csv",keep_default_na=False)
e=pd.read_csv(out/"expert_reference.csv",keep_default_na=False)
data=pd.concat([a,e],ignore_index=True)
sig=pd.read_csv(root/"results/benefit_reliability_066_20261019/annual_action_signatures_800.csv").set_index(["site","regime","seed","year"])
fields=["irrigation_executed_mm","nitrogen_executed_kg_ha"]
rows=[]
for r in data.itertuples():
    site, method, seed = r.site,r.method,int(r.seed)
    for year in range(2014,2024):
        if method=="PPO Top 8":
            source="results/benefit_reliability_066_20261019/annual_action_signatures_800.csv"
            event=pd.DataFrame(json.loads(sig.loc[(site,r.regime,seed,year),"signature"]),columns=["dap",*fields])
        else:
            if method=="R3":
                source=f"results/r3_baseline_comparison_20261115/etcp_replay_20261118/replays/{site}/R3/100080_{seed}/{year}/daily.csv"
            elif method=="SAC":
                source=f"results/sac_8seed_replay_20261119/replays/{site}/SAC/100000_{seed}/{year}/daily.csv"
            elif method=="A2C" and (site,year)==("FQ",2018):
                source=f"results/r3_baseline_comparison_20261115/etcp_replay_20261118/replays/FQ/A2C/100080_{seed}/2018/daily.csv"
            else:
                base=(f"experiments/five_site_masked_a2c_8seed/five_scenario/A2C/{site}/seed_{seed:02d}/tables" if method=="A2C"
                      else f"results/literature_ppo_sac_five_scenario/SAC/{site}/seed_00/tables")
                suffix="_corrected_20261119" if method=="Expert" else ""
                source=f"{base}/{site}_{year}_five_scenario_daily{suffix}.csv"
            event=pd.read_csv(root/source,keep_default_na=False)
            scenario="official_extension_expert" if method=="Expert" else "rl_candidate"
            event=event[event.scenario.eq(scenario)]
            assert len(event),source
        doses=event[fields].apply(pd.to_numeric,errors="raise")
        counts=doses.gt(0).sum().tolist()
        totals=doses.sum().tolist()
        rows.append((site,method,r.regime,seed,year,*counts,*totals,source))
annual=pd.DataFrame(rows,columns=["site","method","regime","seed","year","irrigation_events","fertilization_events","irrigation_check","nitrogen_check","source"])
keys=["site","method","regime","seed"]
assert annual.groupby(keys).size().eq(10).all()
data=data.merge(annual.groupby(keys)[["irrigation_events","fertilization_events","irrigation_check","nitrogen_check"]].mean().reset_index(),on=keys,validate="one_to_one")
for original,check in [("irrigation_mm","irrigation_check"),("nitrogen_kg_ha","nitrogen_check")]:
    mismatch=data[(pd.to_numeric(data[original])-data[check]).abs()>.12]
    assert mismatch.empty,mismatch[[*keys,original,check]].to_string(index=False)
annual.to_csv(out/"event_counts_annual.csv",index=False)
data.to_csv(out/"frequency_efficiency_by_seed.csv",index=False)
methods=["R3","PPO Top 8","A2C","SAC"]
colors=["#2BAD48","#CC2580","#D6A700","#507C9B"]
metrics={"irrigation_events":"Irrigation events per season","fertilization_events":"Fertilization events per season",
         "WP_ET_kg_m3":"Water productivity (kg/m³)","PFP_N":"Partial N productivity (kg/kg N)"}
plt.rcParams.update({"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
for metric,label in metrics.items():
    fig,axes=plt.subplots(1,5,figsize=(12.5,3.4),sharey=True)
    for ax,site in zip(axes,["YC","LC","FQ","SY","HL"]):
        q=data[data.site.eq(site)]
        reference=pd.to_numeric(q.loc[q.method.eq("Expert"),metric]).item()
        ax.axhline(reference,color=".4",ls="--",lw=1)
        ticks=[]
        for x,(method,color) in enumerate(zip(methods,colors)):
            raw=q.loc[q.method.eq(method),metric]
            assert len(raw)==8
            values=pd.to_numeric(raw,errors="coerce").dropna().sort_values()
            ticks.append(f"{'PPO' if method==methods[1] else method}\n{len(values)}/8" if metric=="PFP_N" else ("PPO" if method==methods[1] else method))
            ax.scatter(x+np.linspace(-.17,.13,len(values)),values,color=color,s=23,alpha=.8,zorder=3)
            if len(values):
                ax.errorbar(x+.25,values.mean(),yerr=values.std() if len(values)>1 else None,
                            fmt="o",color=".15",ms=4,capsize=3,lw=1,zorder=4)
        ax.set_title(site,weight="bold")
        ax.set_xticks(range(4),ticks)
        ax.set_xlim(-.42,3.45)
        ax.grid(axis="y",alpha=.22)
    axes[0].set_ylabel(label)
    fig.legend(handles=[Line2D([],[],color=".4",ls="--",label="Expert"),
                        Line2D([],[],color=".15",marker="o",ls="none",label="Mean ± 1 SD")],
               loc="upper center",ncol=2,frameon=False)
    fig.tight_layout(rect=(0,0,1,.9))
    for ext in ("png","pdf"):
        fig.savefig(out/f"seed_{metric}_mean_sd.{ext}",dpi=180)
    plt.close(fig)

