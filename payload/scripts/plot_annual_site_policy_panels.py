from pathlib import Path
from calendar import isleap
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

root=Path("results/five_site_selected_policy_comparison")
out=root/"annual_site_panels_expert_climate"
out.mkdir(exist_ok=True)
chosen=pd.read_csv(root/"case_policies_ten_year/ten_year_metrics.csv")
reference=Path("results/joint_ppo_daily_five_scenario_seed0-3_20261106")
names={"recorded_farmer_template":"Farmer",
       "dssat_auto_external_n":"DSSAT auto","official_extension_expert":"Expert"}
styles={"PPO":("#2789EB","o"),"DQN (stage-mask)":("#FF7A00","D"),"DQN":("#FF7A00","D"),
        "SAC":("#E84DA1","^"),"A2C":("#00AABD","v"),"R3":("#2BAD48","s"),
        "Null":("#9A9DA8","x"),"Farmer":("#F0B51A","P"),
        "DSSAT auto":("#A272E6","h"),"Expert":("#E69F00","*")}
featured={"HL":"SAC","LC":"A2C","YC":"A2C"}
metrics={"yield_kg_ha":"Grain yield (kg/ha)","irrigation_mm":"Irrigation (mm)",
         "nitrogen_kg_ha":"N applied (kg/ha)","WP_ET_kg_m3":"WP_ET (kg/m³)",
         "PFP_N_kg_kg":"PFP_N (kg/kg)","reward":"Common seasonal reward"}
weather_root=Path("DSSAT_auto_validation/multisite_new_cultivar_inputs_013")
corrected_fq=Path("benchmark_results/088_00_fq2018_input_quality_correction/corrected_input/FQ/CNFQ1801.WTH")

def annual_weather(site, year):
    source=corrected_fq if (site,year)==("FQ",2018) else weather_root/site/f"CN{site}{year%100:02d}01.WTH"
    rain=[]
    temperatures=[]
    days=[]
    for line in source.read_text(encoding="utf-8-sig").splitlines():
        cells=line.split()
        if not cells or len(cells[0]) not in (5,7) or not cells[0].isdigit():
            continue
        date=datetime.strptime(cells[0],"%Y%j" if len(cells[0])==7 else "%y%j")
        tmax,tmin,precip=map(float,cells[2:5])
        assert date.year==year and tmax>=tmin>-90 and precip>=0,(source,line)
        days.append(date.timetuple().tm_yday)
        rain.append(precip)
        temperatures.append((tmax+tmin)/2)
    assert days==list(range(1,366+isleap(year))),(source,len(days))
    return dict(site=site,year=year,annual_rainfall_mm=sum(rain),
                annual_mean_temperature_c=sum(temperatures)/len(days),
                weather_days=len(days),weather_source=source.as_posix())

all_data=[]
all_weather=[]
for site in ["FQ","HL","LC","SY","YC"]:
    frames=[]
    for row in chosen[chosen.site.eq(site)&(chosen.method.ne("DQN"))].itertuples():
        path=root/"replays"/site/row.method/f"{row.step}_{row.seed}"/"seasons.csv"
        if (site,row.method)==("HL","SAC"):
            path=root/"replays/HL/SAC/100000_0/seasons.csv"
        if (site,row.method)==("LC","A2C"):
            path=Path("experiments/five_site_masked_a2c_8seed/five_scenario/all_seasons_with_efficiency.csv")
            d=pd.read_csv(path)
            d=d[d.site.eq("LC") & d.method.eq("A2C") & d.seed.eq(2) & d.scenario.eq("rl_candidate")]
            d=d.assign(step=100080)
        else:
            d=pd.read_csv(path)
        assert sorted(d.year)==list(range(2014,2024))
        frames.append(d.assign(source=path.as_posix()))
    path=reference/site/"seed_00/tables"/f"{site}_five_scenario_season_summary.csv"
    baseline=pd.read_csv(path,keep_default_na=False)
    baseline=baseline[baseline.scenario.isin(names)&baseline.year.between(2014,2023)]
    assert len(baseline)==30
    baseline=baseline.rename(columns={"grain_yield_kg_ha":"yield_kg_ha",
                                     "actual_irrigation_mm":"irrigation_mm",
                                     "actual_nitrogen_kg_ha":"nitrogen_kg_ha"})
    for field in ["yield_kg_ha","irrigation_mm","nitrogen_kg_ha","etcp_mm"]:
        baseline[field]=pd.to_numeric(baseline[field],errors="raise")
    baseline["WP_ET_kg_m3"]=baseline.yield_kg_ha/(10*baseline.etcp_mm)
    baseline=baseline.assign(site=site,method=baseline.scenario.map(names),source=path.as_posix())
    frames.append(baseline)
    pfp="PFP_N_kg_kg"
    columns=["site","method","year","seed","step","source",*list(metrics)[:-1]]
    data=pd.concat([f.reindex(columns=columns) for f in frames],ignore_index=True)
    if site=="FQ":
        fixed_root=root/"fq2018_corrected"
        fixed=pd.concat([pd.read_csv(f).assign(source=f.as_posix())
                         for f in fixed_root.glob("replays/FQ/*/*/seasons.csv")],ignore_index=True)
        historic=Path("benchmark_results/088_00_fq2018_input_quality_correction_run_corrected2018/evaluation/051_02_baseline_summary.csv")
        corrected=pd.read_csv(historic,keep_default_na=False)
        corrected=corrected[corrected.scenario.isin(["recorded_farmer_template","official_extension_expert"])]
        corrected=corrected.assign(method=corrected.scenario.map(names),source=historic.as_posix())
        auto_file=fixed_root/"auto_baseline/evaluation/051_01_external_auto_n_summary.csv"
        auto=pd.read_csv(auto_file).assign(method="DSSAT auto",source=auto_file.as_posix())
        corrected=pd.concat([corrected,auto],ignore_index=True)
        corrected=corrected.rename(columns={"grain_yield_kg_ha":"yield_kg_ha",
            "actual_irrigation_mm":"irrigation_mm","actual_nitrogen_kg_ha":"nitrogen_kg_ha"})
        corrected["WP_ET_kg_m3"]=(corrected.yield_kg_ha/(10*corrected.etcp_mm)).fillna(corrected.WP_ET_kg_m3)
        fixed=pd.concat([fixed,corrected],ignore_index=True).reindex(columns=columns)
        assert len(fixed)==7 and fixed.year.eq(2018).all() and fixed.WP_ET_kg_m3.notna().all()
        assert set(fixed.method)==set(data.method)
        data=pd.concat([data[data.year.ne(2018)],fixed],ignore_index=True)
    data[pfp]=data.yield_kg_ha/data.nitrogen_kg_ha.where(data.nitrogen_kg_ha.gt(0))
    data["reward"]=.158*data.yield_kg_ha-1.1*data.irrigation_mm-.79*data.nitrogen_kg_ha
    assert not data.duplicated(["method","year"]).any()
    data = data[~data.method.isin(["Farmer", "DSSAT auto"])].copy()
    assert set(data.method) == {"PPO", "SAC", "A2C", "R3", "Expert"}
    data.to_csv(out/f"{site}_annual_metrics.csv",index=False)
    all_data.append(data)

    first=2014
    years=list(range(first,2024))
    fig,axes=plt.subplots(3,2,figsize=(12,9),sharex=True)
    for k,(ax,(field,label)) in enumerate(zip(axes.flat,list(metrics.items())[:-1])):
        for method,(color,marker) in styles.items():
            s=data[data.method.eq(method)].set_index("year").reindex(years)
            if s[field].isna().all() and method not in set(data.method):
                continue
            baseline=method in names.values()
            ax.plot(years,s[field],color=color,marker=marker,markersize=4.8,
                    linestyle="--" if baseline else "-",linewidth=2.65 if method==featured.get(site) else (1.35 if baseline else 1.75),label=method)
        if field == "PFP_N_kg_kg":
            sac = data[data.method.eq("SAC") & data.nitrogen_kg_ha.eq(0)]
            ax.plot(sac.year, [-.06]*len(sac), linestyle="none", marker="x", markersize=6,
                    color=styles["SAC"][0], transform=ax.get_xaxis_transform(), clip_on=False)
            ax.tick_params(axis="x", pad=12)
        ax.set_ylabel(label)
        ax.set_xticks(sorted(set([first,2014,2016,2018,2020,2022,2023])))
        ax.grid(axis="y",alpha=.16)
        ax.text(.015,.965,f"({chr(97+k)})",transform=ax.transAxes,va="top",fontweight="bold")
        ax.spines[["top","right"]].set_visible(False)
    climate=pd.DataFrame([annual_weather(site,year) for year in years])
    all_weather.append(climate)
    ax=axes.flat[-1]
    rain_color="#2688B5"
    temp_color="#DF6547"
    ax.bar(climate.year,climate.annual_rainfall_mm,color=rain_color,alpha=.72,width=.64)
    ax.set_ylabel("Annual rainfall (mm)",color=rain_color)
    ax.tick_params(axis="y",labelcolor=rain_color)
    ax.grid(axis="y",alpha=.16)
    ax.set_axisbelow(True)
    ax.text(.015,.965,"(f)",transform=ax.transAxes,va="top",fontweight="bold")
    ax.spines["top"].set_visible(False)
    temp=ax.twinx()
    temp.plot(climate.year,climate.annual_mean_temperature_c,color=temp_color,marker="o",lw=1.6)
    temp.set_ylabel("Annual mean air temperature (°C)",color=temp_color)
    temp.tick_params(axis="y",labelcolor=temp_color)
    temp.spines["top"].set_visible(False)
    fig.suptitle(f"{site} | Annual outcomes of selected policies",y=.985)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="upper center",
               bbox_to_anchor=(.5,.956),ncol=5,frameon=False)
    note = "Pink × below PFP_N: SAC applied no nitrogen; the ratio is undefined."
    if site=="FQ":
        note="FQ 2018 re-evaluated with the archived Tmin correction. "+note
    fig.text(.1,.035,note,fontsize=9)
    fig.tight_layout(rect=(0,.055,1,.89))
    file=out/f"{site}_annual_policy_metrics.png"
    fig.savefig(file,dpi=170)
    plt.close(fig)
    with Image.open(file) as image:
        image.verify()
pd.concat(all_data).to_csv(out/"all_sites_annual_metrics.csv",index=False)
pd.concat(all_weather).to_csv(out/"all_sites_annual_climate.csv",index=False)







