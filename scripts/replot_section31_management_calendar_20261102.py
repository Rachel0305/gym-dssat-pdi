from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/section31_revision_20261102"
events=pd.read_csv(OUT/"representative_management_events.csv")
mgmt=pd.read_csv(OUT/"representative_management_behavior_summary.csv").set_index("site")
flags=pd.read_csv(OUT/"all_40_policy_screen_audit.csv")
years=list(range(2014,2024))
site_order=["SY","HL","LC","FQ","YC"]
fig,axes=plt.subplots(2,5,figsize=(16.0,8.0),sharex="col",sharey="row")
fig.subplots_adjust(left=.095,right=.99,top=.87,bottom=.16,hspace=.22,wspace=.18)
representatives={s:int(mgmt.loc[s,"seed"]) for s in ["SY","HL","LC","FQ"]}
for col,site in enumerate(site_order):
    for row in range(2):
        ax=axes[row,col]
        if site=="YC":
            ax.set_facecolor("#f3f4f6")
            if row==0:
                ax.text(.5,.62,"0/8 fixed-100K policies\nmet either exploratory screen",ha="center",va="center",transform=ax.transAxes,fontsize=9.2,weight="bold")
                ax.text(.5,.34,"Matched 100K daily action logs\nnot found in reviewed archive",ha="center",va="center",transform=ax.transAxes,fontsize=8.2)
            else:
                ax.text(.5,.53,"No matched action calendar",ha="center",va="center",transform=ax.transAxes,fontsize=8.5)
            ax.set_xlim(0,120); ax.set_xticks([1,30,60,90,120]); ax.grid(axis="x",alpha=.18)
        else:
            d=events[events.site.eq(site)].copy()
            field="safe_action_amir" if row==0 else "safe_action_anfer"
            d[field]=pd.to_numeric(d[field],errors="coerce").fillna(0)
            ev=d[d[field].gt(0)]
            y=pd.to_numeric(ev.year,errors="coerce").astype(int).to_numpy()
            color="#2878a4" if row==0 else "#c77a25"
            if site=="FQ":
                ax.axhspan(2017.5,2018.5,facecolor="#fff1d6",edgecolor="#c8892c",hatch="///",alpha=.35,linewidth=0,zorder=0)
            sizes=18+ev[field].to_numpy(float)*.9
            ax.scatter(pd.to_numeric(ev.dap,errors="coerce"),y,s=sizes,color=color,alpha=.82,edgecolor="white",linewidth=.5,zorder=3)
            ax.set_xlim(0,120); ax.set_xticks([1,30,60,90,120]); ax.grid(axis="x",alpha=.18,zorder=0)
        ax.set_yticks(years); ax.set_ylim(2013.5,2023.5); ax.invert_yaxis()
        if col==0: ax.tick_params(axis="y",labelsize=8.5)
        else: ax.tick_params(axis="y",labelleft=False)
        if row==0:
            if site=="YC": title="YC | limitation"
            else:
                f=flags[(flags.site.eq(site))&(flags.seed.eq(representatives[site]))].iloc[0]
                cls="yield-gain" if bool(f.yield_gain) else "N3"
                title=f"{site} | seed {representatives[site]} ({cls})"
            ax.set_title(title,fontsize=10.5,weight="bold",pad=8)
        if row==1: ax.tick_params(axis="x",labelsize=8.2)
fig.suptitle("PPO management events across the ten evaluation years",fontsize=15,weight="bold",y=.985)
fig.text(.5,.925,"Horizontal position = days after planting; marker size scales with dose within each panel",ha="center",fontsize=9.4,color="#444444")
fig.text(.022,.705,"Irrigation amount (mm)",rotation=90,ha="center",va="center",fontsize=9.5,weight="bold")
fig.text(.022,.285,"Nitrogen application (kg N ha⁻¹)",rotation=90,ha="center",va="center",fontsize=9.5,weight="bold")
fig.supxlabel("Days after planting (DAP)",fontsize=10.5,y=.105)
fig.legend(handles=[Line2D([0],[0],marker="o",color="w",markerfacecolor="#2878a4",markersize=7,label="Irrigation event"),Line2D([0],[0],marker="o",color="w",markerfacecolor="#c77a25",markersize=7,label="Nitrogen application")],loc="lower center",bbox_to_anchor=(.52,.045),ncol=2,frameon=False,fontsize=9.5)
fig.text(.5,.012,"The hatched FQ 2018 row has a zero final-grain record in the archived daily file and is shown for action timing only.",ha="center",fontsize=8.2)
for ext in ["png","svg","pdf"]: fig.savefig(OUT/f"figure1_management_calendar.{ext}",dpi=220,bbox_inches="tight")
plt.close(fig)
print("Updated Figure 1 from the archived action-event CSV; no simulation was run.")
