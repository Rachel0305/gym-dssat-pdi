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
data=pd.read_csv(out/"frequency_efficiency_by_seed.csv")
methods=["R3","PPO Top 8","A2C","SAC"]
colors=["#2BAD48","#CC2580","#D6A700","#507C9B"]
metrics={"irrigation_mm":"Irrigation applied (mm/season)",
         "nitrogen_kg_ha":"Nitrogen applied (kg N/ha/season)"}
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

