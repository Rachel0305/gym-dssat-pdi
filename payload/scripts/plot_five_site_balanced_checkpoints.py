from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

out=Path("results/five_site_selected_policy_comparison")
short=pd.read_csv(out/"shortlist.csv")
methods=["PPO","DQN","SAC","A2C","R3"]
sites=["FQ","HL","LC","SY","YC"]
refs={"null":"Null","recorded_farmer_template":"Recorded template",
      "dssat_auto_external_n":"DSSAT auto + external N","official_extension_expert":"Official expert"}
features=[]
reviews=[]
for c in short.itertuples():
    dest=out/"replays"/c.site/c.method/f"{c.step}_{c.seed}"
    s=pd.read_csv(dest/"seasons.csv")
    signatures=[]
    for row in s.itertuples():
        p=dest/str(row.year)/"daily.csv"
        d=pd.read_csv(p)
        d=d[["date","rainfall_mm","water_stress_index_wspd","nitrogen_stress_index_nstd",
             "irrigation_executed_mm","nitrogen_executed_kg_ha"]].copy()
        date=pd.to_datetime(d.date,format="mixed")
        dap=(date-date.min()).dt.days+1
        signature=tuple((int(k),round(i,2),round(n,2)) for k,i,n in zip(dap,d.irrigation_executed_mm,
                   d.nitrogen_executed_kg_ha) if i>0 or n>0)
        signatures.append(signature)
        values=dict(site=c.site,method=c.method,step=c.step,seed=c.seed,year=row.year,source=p.as_posix())
        for field, column, small in [("i","irrigation_executed_mm",15),("n","nitrogen_executed_kg_ha",40)]:
            q=d[column]
            positive=q.gt(0)
            count=int(positive.sum())
            minor=int((positive & q.le(small+.01)).sum())
            values.update({field+"_number":count,field+"_total":q.sum(),
                field+"_first":int(dap[positive].iloc[0]) if count else 0,
                field+"_early":q[dap.le(10)].sum()/q.sum() if count else 0,
                field+"_small_frequent":minor>=4 and minor>count/2})
        values["grain_kg_ha"] = row.yield_kg_ha
        features.append(values)
    f=pd.DataFrame(features[-len(s):])
    assert s.year.nunique()==10
    many=int((f.i_small_frequent | f.n_small_frequent).sum())
    unique=len(set(signatures))
    reviews.append(dict(site=c.site,method=c.method,seed=c.seed,step=c.step,model=c.model,
        unique_schedules=unique,frequent_small_years=many,eligible=unique>1 and many<=2,
        **s[["yield_kg_ha","irrigation_mm","nitrogen_kg_ha","WP_ET_kg_m3","PFP_N_kg_kg"]].mean().to_dict(),
        PFP_N_valid_seasons=s.PFP_N_kg_kg.count()))
pool=pd.DataFrame(reviews)
ranking=[]
for _,g in pool.groupby(["site","method"]):
    g=g.copy()
    g["balance"]=.5*g.yield_kg_ha.rank(pct=True)+.25*g.irrigation_mm.rank(pct=True,ascending=False)+.25*g.nitrogen_kg_ha.rank(pct=True,ascending=False)
    g["yield_floor"]=g.yield_kg_ha.ge(.75*g.yield_kg_ha.max())
    g["qualified"]=g.eligible & g.yield_floor
    ranking.append(g.sort_values(["qualified","yield_floor","balance","unique_schedules","frequent_small_years","step","seed"],
                                  ascending=[False,False,False,False,True,True,True]))
ranking=pd.concat(ranking)
ranking.to_csv(out/"ten_year_candidate_audit.csv",index=False)
selected=ranking.drop_duplicates(["site","method"]).copy()
selected.to_csv(out/"ten_year_selected_metrics.csv",index=False)
features=pd.DataFrame(features)
features.to_csv(out/"candidate_daily_behavior_features.csv",index=False)
metrics={"yield_kg_ha":"Grain yield (kg/ha)","irrigation_mm":"Irrigation (mm)",
         "nitrogen_kg_ha":"N applied (kg/ha)","WP_ET_kg_m3":"WP_ET (kg/m³)","PFP_N_kg_kg":"PFP_N (kg/kg)"}
colors=dict(PPO="#0072B2",DQN="#D55E00",SAC="#CC79A7",A2C="#555555",R3="#009E73")
fig,axes=plt.subplots(3,2,figsize=(12,9))
for ax,(field,label) in zip(axes.flat,metrics.items()):
    for j,method in enumerate(methods):
        sm=selected[selected.method.eq(method)].set_index("site").reindex(sites)
        xx=np.arange(len(sites))
        ax.plot(xx,sm[field],marker="o",ms=4,lw=1.6,color=colors[method],label=method)
        for x,row in zip(xx,sm.itertuples()):
            if pd.isna(getattr(row,field)):
                ax.plot(x,.04,transform=ax.get_xaxis_transform(),marker="x",color=colors[method],ms=4)
            elif not row.qualified:
                ax.plot(x,getattr(row,field),marker="o",ms=4,mfc="white",mec=colors[method])
    ax.set(xticks=range(len(sites)),xticklabels=sites,ylabel=label)
    ax.grid(axis="y",alpha=.15)
axes.flat[-1].axis("off")
axes.flat[-1].text(.05,.7,"○  Candidate did not meet all selection criteria\n×  Unavailable or undefined",transform=axes.flat[-1].transAxes)
fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="upper center",ncol=5,frameon=False)
fig.tight_layout(rect=(0,0,1,.95))
fig.savefig(out/"five_site_ten_year_metrics.png",dpi=170)
plt.close(fig)
scores=[]
case_features=[]
for site in sites:
    g=selected[selected.site.eq(site)]
    d=features.merge(g[["site","method","seed","step"]],on=["site","method","seed","step"])
    distances=[]
    for method,rows in d.groupby("method"):
        vals=rows[["i_number","i_total","i_first","i_early","n_number","n_total","n_first","n_early"]]
        span=vals.max()-vals.min()
        dis=((vals-vals.median()).abs()/span.where(span.gt(0))).mean(axis=1).fillna(0)
        distances.append(rows[["year"]].assign(distance=dis))
    score=pd.concat(distances).groupby("year").distance.mean()
    scores.extend(dict(site=site,year=y,distance=v) for y,v in score.items())
    year=min(score.index,key=lambda y:(round(score.loc[y],10),y in [2014,2018],y!=2023,y))
    options=features[features.site.eq(site)&features.year.eq(year)].merge(
        pool[["site","method","seed","step","eligible","unique_schedules"]],
        on=["site","method","seed","step"],validate="one_to_one")
    case_winners=[]
    for method,candidates in options.groupby("method"):
        candidates=candidates.copy()
        floor=candidates.grain_kg_ha.ge(.75*candidates.grain_kg_ha.max())
        candidates["qualified"]=floor & candidates.eligible & ~(
            candidates.i_small_frequent | candidates.n_small_frequent)
        candidates["balance"]=.5*candidates.grain_kg_ha.rank(pct=True)+.25*candidates.i_total.rank(pct=True,ascending=False)+.25*candidates.n_total.rank(pct=True,ascending=False)
        candidates["yield_floor"]=floor
        case_winners.append(candidates.sort_values(
            ["qualified","yield_floor","balance","unique_schedules","step","seed"],
            ascending=[False,False,False,False,True,True]).iloc[0])
    d=g=pd.DataFrame(case_winners)
    daily=[]
    for row in d[d.year.eq(year)].itertuples():
        record=g[g.method.eq(row.method)].iloc[0]
        daily_case=pd.read_csv(row.source)
        season_file=Path(row.source).parent/"season.json"
        import json
        season_case=json.loads(season_file.read_text(encoding="utf-8"))
        i=daily_case.irrigation_executed_mm
        n=daily_case.nitrogen_executed_kg_ha
        case_features.append(dict(site=site,year=year,method=row.method,seed=row.seed,step=row.step,
            qualified=bool(record.qualified),grain_kg_ha=season_case["yield_kg_ha"],
            irrigation_mm=row.i_total,irrigation_events=row.i_number,first_irrigation_dap=row.i_first,
            irrigation_early_fraction=row.i_early,
            small_irrigation_fraction=((i.gt(0)&i.le(15.01)).sum()/row.i_number if row.i_number else None),
            nitrogen_kg_ha=row.n_total,nitrogen_events=row.n_number,first_nitrogen_dap=row.n_first,
            nitrogen_early_fraction=row.n_early,
            small_nitrogen_fraction=((n.gt(0)&n.le(40.01)).sum()/row.n_number if row.n_number else None),
            WP_ET_kg_m3=season_case["WP_ET_kg_m3"],PFP_N_kg_kg=season_case["PFP_N_kg_kg"]))
    for row in d[d.year.eq(year)].itertuples():
        daily.append(pd.read_csv(row.source).assign(policy=row.method))
    ref=Path("results/joint_ppo_daily_five_scenario_seed0-3_20261106")/site/"seed_00/tables"/f"{site}_five_scenario_daily.csv"
    base=pd.read_csv(ref,keep_default_na=False)
    for k in refs:
        daily.append(base[base.year.eq(year)&base.scenario.eq(k)].assign(policy=k))
    columns=["date","rainfall_mm","irrigation_executed_mm","nitrogen_executed_kg_ha",
             "water_stress_index_wspd","nitrogen_stress_index_nstd","soil_water_mm","policy"]
    daily=pd.concat([x[columns] for x in daily],ignore_index=True)
    daily.date=pd.to_datetime(daily.date,format="mixed")
    daily.to_csv(out/f"{site}_{year}_daily.csv",index=False)
    rain=daily.assign(rainfall_mm=pd.to_numeric(daily.rainfall_mm,errors="raise")).groupby("date").rainfall_mm
    assert (rain.max()-rain.min()).le(.11).all(),site
    rain=rain.first()
    max_n = pd.to_numeric(daily.nitrogen_executed_kg_ha).max()
    fig,axes=plt.subplots(9,1,figsize=(11,14),sharex=True,sharey=True)
    for j,(ax,method) in enumerate(zip(axes,methods+list(refs))):
        rows=daily[daily.policy.eq(method)]
        label=refs.get(method,method)
        if method in methods and not rows.empty:
            record=g[g.method.eq(method)].iloc[0]
            label+=f" · seed {record.seed}, {record.step:,} steps"
            if not record.qualified:
                label+=" · criteria unmet"
        ax.set_title(f"({chr(97+j)}) {label}",loc="left",fontsize=9)
        if rows.empty:
            ax.text(.5,.45,"No comparable evaluation",transform=ax.transAxes,ha="center")
            continue
        b=ax.bar(rain.index,rain,color="#c4dce9")
        i=ax.vlines(rows.date,0,pd.to_numeric(rows.irrigation_executed_mm),color="#b43d31",lw=1.7)
        n_axis=ax.twinx()
        n=n_axis.vlines(rows.date,0,pd.to_numeric(rows.nitrogen_executed_kg_ha),color="#50722d",lw=1.7)
        n_axis.set(ylim=(0,max(1, max_n*1.1)),ylabel="N (kg/ha)")
        stress=ax.twinx()
        stress.spines.right.set_position(("outward",45))
        w,=stress.plot(rows.date,pd.to_numeric(rows.water_stress_index_wspd),color="#15668b",lw=1.25)
        ns,=stress.plot(rows.date,pd.to_numeric(rows.nitrogen_stress_index_nstd),color="#80548e",ls="--",lw=1.25)
        stress.set(ylim=(-.025,1.025),yticks=[0,.5,1],ylabel="Stress")
        ax.set_ylabel("Water (mm)")
    fig.suptitle(f"{site} · {year}",y=.995)
    fig.legend([b,i,n,w,ns],["Rainfall","Irrigation","N applied","Water stress","N stress"],
               loc="upper center",bbox_to_anchor=(.5,.978),ncol=5,frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout(rect=(0,0,1,.95))
    fig.savefig(out/f"{site}_{year}_daily_measures.png",dpi=150)
    plt.close(fig)
pd.DataFrame(scores).to_csv(out/"representative_year_scores.csv",index=False)
case_table=pd.DataFrame(case_features)
case_table.to_csv(out/"representative_year_policy_features.csv",index=False)
with (out/"案例年策略分析.md").open("w",encoding="utf-8") as report:
    report.write("# 五站共同代表年的措施特征\n\n")
    report.write("首次投入按逐日输出的起始日计数。零事件的首次投入记为 0。"
                 "次数指有正投入的日期数；十年均值及选种依据详见试验记录。\n\n")
    for (site,year),g in case_table.groupby(["site","year"]):
        report.write(f"## {site} {year}\n\n")
        report.write("| 算法 | seed / 步数 | 产量 kg/ha | 灌溉 mm / 次 / 首日 | 施氮 kg/ha / 次 / 首日 | 小剂量比例 水 / 氮 | 筛选条件 |\n")
        report.write("|---|---|---:|---|---|---|---|\n")
        for r in g.itertuples():
            i_first = str(r.first_irrigation_dap) if r.irrigation_events else "—"
            n_first = str(r.first_nitrogen_dap) if r.nitrogen_events else "—"
            i_small = f"{r.small_irrigation_fraction:.0%}" if r.irrigation_events else "—"
            n_small = f"{r.small_nitrogen_fraction:.0%}" if r.nitrogen_events else "—"
            qualify="满足" if r.qualified else "未全部满足"
            report.write(f"| {r.method} | {r.seed} / {r.step} | {r.grain_kg_ha:,.0f} | "
                         f"{r.irrigation_mm:g} / {r.irrigation_events} / {i_first} | "
                         f"{r.nitrogen_kg_ha:g} / {r.nitrogen_events} / {n_first} | "
                         f"{i_small} / {n_small} | {qualify} |\n")
        if site!="YC":
            report.write("\n基础 DQN 缺少该站可比的正式评估。\n")
        report.write("\n")
for p in out.glob("*.png"):
    with Image.open(p) as im:
        im.verify()



