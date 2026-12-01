from pathlib import Path
import pandas as pd
p=Path("results/five_site_selected_policy_comparison")
src=Path("scripts/plot_annual_site_multiseed.py").read_text(encoding="utf-8-sig")
case=pd.read_csv(p/"representative_year_policy_features.csv").query("method not in ['SAC','DQN']")
sac=pd.read_csv(p/"sac_case_selection/sac_selected.csv").assign(method="SAC")
keys=["site","method","year","seed","step"]
chosen=pd.concat([case[keys],sac[keys]],ignore_index=True)
assert len(chosen)==20 and not chosen.duplicated(["site","method"]).any()
cols=["yield_kg_ha","irrigation_mm","nitrogen_kg_ha","WP_ET_kg_m3","PFP_N"]
frames=[]
for r in chosen.itertuples():
    folder=Path("replays")/r.site/r.method/f"{r.step}_{r.seed}"/"seasons.csv"
    d=pd.read_csv(p/folder)
    if r.site=="FQ":
        corrected=pd.read_csv(p/"fq2018_corrected"/folder)
        assert corrected.year.tolist()==[2018]
        d=pd.concat([d[d.year.ne(2018)],corrected],ignore_index=True)
    assert sorted(d.year)==list(range(2014,2024))
    assert d.seed.eq(r.seed).all() and d.step.eq(r.step).all()
    frames.append(d.rename(columns={"PFP_N_kg_kg":"PFP_N"}).assign(case_year=r.year))
previous=p/"annual_site_panels_multiseed_expert_gray"
expert=pd.read_csv(previous/"annual_seed_means.csv").query("method=='Expert'")
means=pd.concat([*frames,expert],ignore_index=True)
means["policies"]=1
means["PFP_N_valid"]=means.PFP_N.notna().astype(int)
assert len(means)==250 and not means.duplicated(["site","method","year"]).any()
out=p/"annual_site_panels_case_overlap"
out.mkdir(exist_ok=True)
means[["site","method","year","seed","step","case_year",*cols]].to_csv(out/"annual_case_policy_metrics.csv",index=False)
chosen.to_csv(out/"case_checkpoint_selection.csv",index=False)
climate=pd.read_csv(previous/"all_sites_annual_climate.csv")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
plot=src[src.index("labels="):]
plot=plot.replace('"PPO Top 8"','"PPO"').replace('Annual means across selected policy runs','Annual outcomes of case-study policies')
plot=plot.replace(' fig.suptitle(', ' for ax in axes.flat:\n  ax.axvline(int(chosen.loc[chosen.site.eq(site),"year"].iloc[0]),color="#AAB1B8",lw=1,alpha=.6,zorder=0)\n fig.suptitle(')
plot=plot.replace('PFP_N uses positive-N seeds; crosses below the axis indicate all seeds applied zero N.', 'Gray guide: case-study year. ×: PFP_N undefined when no nitrogen was applied.')
plot=plot.replace('_annual_multiseed.png','_annual_case_checkpoints.png')
overlap = """
  wide=rows.pivot(index="year",columns="method",values=col).reindex(years)
  for i,left in enumerate(styles):
   for right in list(styles)[i+1:]:
    same=wide[left].notna() & wide[right].notna() & ((wide[left]-wide[right]).abs()<=1e-8)
    for j in range(1,len(years)):
     if same.iloc[j-1] and same.iloc[j]:
      xx=years[j-1:j+1]
      yy=wide[left].iloc[j-1:j+1]
      ax.plot(xx,yy,color=styles[left][0],lw=4.2,zorder=4,solid_capstyle="butt")
      ax.plot(xx,yy,color=styles[right][0],lw=1.45,zorder=5,solid_capstyle="butt")
    if same.any():
     xx=wide.index[same]
     yy=wide.loc[same,left]
     ax.scatter(xx,yy,s=66,facecolors="white",edgecolors=styles[left][0],linewidths=1.4,zorder=6)
     ax.scatter(xx,yy,s=19,color=styles[right][0],zorder=7)
"""
plot=plot.replace("  ax.set_ylabel(label)",overlap+"  ax.set_ylabel(label)")
plot=plot.replace("Gray guide: case-study year. ×: PFP_N undefined when no nitrogen was applied.",
                  "Two-tone marks: coincident values. Gray guide: case year. ×: PFP_N undefined.")
exec(plot)

