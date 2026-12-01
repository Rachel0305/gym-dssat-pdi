from pathlib import Path
import pandas as pd

root=Path("results/five_site_selected_policy_comparison")
out=root/"case_year_panels_seven_scenarios_2023"
out.mkdir(exist_ok=True)
chosen=pd.read_csv(root/"representative_year_policy_features.csv").query("method in ['PPO','A2C','R3']")
sac=pd.read_csv(root/"sac_case_selection/sac_selected.csv").assign(method="SAC")
keys=["site","method","seed","step"]
chosen=pd.concat([chosen[keys],sac[keys]],ignore_index=True)
assert len(chosen)==20 and not chosen.duplicated(["site","method"]).any()
fields=["date","rainfall_mm","irrigation_executed_mm","nitrogen_executed_kg_ha","water_stress_index_wspd","nitrogen_stress_index_nstd","soil_water_mm","policy"]
audit=[]
for site,group in chosen.groupby("site"):
    base=Path(f"results/joint_ppo_daily_five_scenario_seed0-3_20261106/{site}/seed_00/tables/{site}_five_scenario_daily.csv")
    refs=pd.read_csv(base,keep_default_na=False)
    refs=refs[refs.year.eq(2023)&refs.scenario.isin(["recorded_farmer_template","dssat_auto_external_n","official_extension_expert"])]
    parts=[refs.rename(columns={"scenario":"policy"})[fields]]
    for r in group.itertuples():
        path=root/f"replays/{site}/{r.method}/{r.step}_{r.seed}/2023/daily.csv"
        part=pd.read_csv(path).assign(policy=r.method)
        assert part.year.eq(2023).all()
        parts.append(part[fields])
        audit.append(dict(site=site,method=r.method,seed=r.seed,step=r.step,source=str(path),
                          irrigation_events=int(part.irrigation_executed_mm.gt(0).sum()),
                          nitrogen_events=int(part.nitrogen_executed_kg_ha.gt(0).sum())))
    daily=pd.concat(parts,ignore_index=True)
    daily["date"]=pd.to_datetime(daily.date,format="mixed")
    daily[fields[1:-1]]=daily[fields[1:-1]].apply(pd.to_numeric,errors="coerce")
    rain=daily.groupby("date").rainfall_mm
    assert (rain.max()-rain.min()).dropna().le(.11).all(),site
    daily.to_csv(out/f"{site}_2023_daily.csv",index=False)
pd.DataFrame(audit).to_csv(out/"checkpoint_sources_and_events.csv",index=False)
script=Path("scripts/plot_current_case_year_panels.py")
code=script.read_text(encoding="utf-8-sig").split('annual=root/')[0]
code=code.replace('source=root/"sac_case_selection"','source=root/"case_year_panels_seven_scenarios_2023"')
code=code.replace('out=root/"case_year_panels_no_dqn_null"','out=source')
code=code.replace('year=int(record.year)','year=2023')
code=code.replace('    rain=data.groupby', '    data[fields[1:-1]]=data[fields[1:-1]].apply(pd.to_numeric,errors="coerce")\n    rain=data.groupby')
code=code.replace('source/"sac_selected.csv"','root/"sac_case_selection/sac_selected.csv"')
exec(compile(code,str(script),"exec"))
assert len(list(out.glob("*_2023_daily_measures.png")))==5
print(pd.DataFrame(audit).query("method=='SAC'").drop(columns="source").to_string(index=False))


