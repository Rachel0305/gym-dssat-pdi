from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

out = Path(__file__).resolve().parents[1]/"results/sy_policy_response_pilot_20261120"
data = pd.read_csv(out/"response_points.csv")
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                     "axes.spines.right":False,"pdf.fonttype":42,"svg.fonttype":"none"})
styles = {"R3":("#078169","o"),"PPO":("#a23b73","s"),"A2C":("#ac6400","^"),"SAC":("#28639f","D")}
fig, axes = plt.subplots(2,2,figsize=(8,5.6),sharex="col")
fig.subplots_adjust(left=.115,right=.97,bottom=.135,top=.81,wspace=.33,hspace=.23)
fig.text(.115,.96,"When does the policy choose to act?",fontsize=16,weight="bold")
fig.text(.115,.906,"SY 2023  |  Above zero: operation selected",color=".35")
for col,target in enumerate(("Irrigation","Nitrogen")):
    part = data[data.target.eq(target)]
    points = part.drop_duplicates("state")
    spread = np.ptp(points.stress)
    for row,methods in enumerate((["SAC"],["R3","PPO","A2C"])):
        ax = axes[row,col]
        ax.set_facecolor("#f8fafc")
        ax.axhline(0,color=".42",ls=(0,(4,3)),lw=.9,zorder=1)
        ax.grid(axis="y",color="#dce3ea",lw=.65)
        for method in methods:
            group = part[part.method.eq(method)]
            color, marker = styles[method]
            ax.scatter(group.stress,group.margin_pp,s=15,alpha=.28,color=color,marker=marker,linewidths=0,zorder=3)
            if col == 0:
                center = group.groupby("stress")[["stress","margin_pp"]].median()
            else:
                bins = pd.cut(group.stress, np.linspace(0,group.stress.max(),7),include_lowest=True)
                center = group.groupby(bins,observed=True)[["stress","margin_pp"]].median()
            ax.scatter(center.stress,center.margin_pp,s=45,color=color,marker=marker,edgecolors="white",linewidths=.65,zorder=4)
        ax.set_xlim(-.05*spread,1.07*spread)
        ax.set_ylim((-60,5) if row==0 else (-1.2,2.15))
        ax.text(.02,.91, chr(97+row*2+col),transform=ax.transAxes,weight="bold")
        if row==0:
            ax.set_title(f"{target}  |  {len(points)} states",loc="left",weight="bold",pad=8)
        else:
            ax.set_xlabel("Water stress (SWFAC)" if col==0 else "Nitrogen stress (NSTRES)")
        if col==0:
            ax.set_ylabel("SAC margin (pp)" if row==0 else "Other policies (pp)")
    if col==0:
        ticks=sorted(points.stress.unique())
        axes[1,col].set_xticks(ticks,[f"{x:.2f} (n={int(points.stress.eq(x).sum())})" for x in ticks])
fig.legend(handles=[Line2D([],[],color=c,marker=m,ls="none",label=k) for k,(c,m) in styles.items()],
           loc="upper right",bbox_to_anchor=(.98,.958),ncol=4,frameon=False,handletextpad=.15,columnspacing=.65)
fig.text(.115,.035,"Faint points: individual states. Solid markers: medians at each water-stress level or within nitrogen-stress bins.",fontsize=8,color=".35")
for ext in ("png","pdf","svg"):
    fig.savefig(out/f"response_curves_redesign.{ext}",dpi=200)
plt.close(fig)

