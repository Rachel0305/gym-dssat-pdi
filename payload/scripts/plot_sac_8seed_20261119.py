from pathlib import Path
import importlib.util
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root=Path.cwd()
out=root/"results/literature_ppo_sac_five_scenario"
replays=root/"results/sac_8seed_replay_20261119/replays"
spec=importlib.util.spec_from_file_location("layout",out/"scripts/reference_layout.py")
layout=importlib.util.module_from_spec(spec)
spec.loader.exec_module(layout)
annual=[]
index=[]
metrics={"yield_kg_ha":"Yield (kg/ha)","irrigation_mm":"Irrigation (mm)",
"nitrogen_kg_ha":"Nitrogen (kg/ha)","WP_ET_kg_m3":"WP_ET (kg/m³)","PFP_N":"PFP_N (kg/kg)"}
for site in ("FQ","YC","LC","SY","HL"):
    import time
    while not (replays/f"{site}/SAC/100000_7/seasons.csv").exists():
        time.sleep(20)
    baseline=pd.read_csv(root/f"results/joint_ppo_daily_five_scenario_seed0-3_20261106/{site}/seed_00/tables/{site}_five_scenario_daily.csv",keep_default_na=False)
    baseline=baseline[baseline.scenario.ne("rl_candidate")]
    reference=pd.read_csv(root/f"results/r3_baseline_comparison_20261115/R3/{site}A/{site}A_annual_five_scenario_metrics_corrected.csv",keep_default_na=False)
    reference=reference[(reference.seed==0)&reference.scenario.ne("rl_candidate")]
    if site=="FQ":
        corrected=pd.read_csv(root/"benchmark_results/088_00_fq2018_input_quality_correction_run_corrected2018/evaluation/051_02_baseline_summary.csv",keep_default_na=False)
        fixed=[]
        for scenario in layout.SCENARIOS[:-1]:
            if scenario=="dssat_auto_external_n":
                snap=root/"results/five_site_selected_policy_comparison/fq2018_corrected/auto_baseline/snapshots/FQA/2018/dssat_auto_irrigation_external_n_rule"
            else:
                snap=root/corrected.set_index("scenario").loc[scenario,"snapshot_path"]
            clean=root/f"results/sac_8seed_replay_20261119/baseline_clean/{scenario}"
            clean.mkdir(parents=True,exist_ok=True)
            for name in ("Weather.OUT","PlantGro.OUT","SoilWat.OUT","MgmtEvent.OUT"):
                text=(snap/name).read_text(encoding="latin-1")
                marker=text.rfind("*DSSAT Cropping System Model")
                assert marker>=0
                (clean/name).write_text(text[marker:],encoding="latin-1")
            fixed.append(layout.daily_from_snapshot(clean,2018,scenario))
        baseline=pd.concat([baseline[baseline.year.ne(2018)],*fixed],ignore_index=True)
    for seed in range(8):
        dest=out/f"SAC/{site}/seed_{seed:02d}"
        figs=dest/"figures";tables=dest/"tables"
        figs.mkdir(parents=True,exist_ok=True);tables.mkdir(exist_ok=True)
        seasons=pd.read_csv(replays/f"{site}/SAC/100000_{seed}/seasons.csv")
        assert len(seasons)==10
        seasons=seasons.assign(scenario="rl_candidate",PFP_N=lambda d:d.yield_kg_ha/d.nitrogen_kg_ha.where(d.nitrogen_kg_ha.gt(0)))
        combined=pd.concat([reference.assign(seed=seed),seasons],ignore_index=True)
        combined["method"]="SAC"
        combined["site"]=site
        combined["score"]=.158*combined.yield_kg_ha-1.1*combined.irrigation_mm-.79*combined.nitrogen_kg_ha
        combined.to_csv(tables/"season_summary_corrected_20261119.csv",index=False)
        annual.append(combined)
        import shutil
        backup=root/f"backups/sac_figures_20261119/{site}/seed_{seed:02d}"
        if seed < 3 and not backup.exists():
            shutil.copytree(figs,backup)
        layout.SITE=site; layout.METHOD="SAC"; layout.SEED=seed
        for year in range(2014,2024):
            daily=pd.read_csv(replays/f"{site}/SAC/100000_{seed}/{year}/daily.csv",keep_default_na=False)
            daily=pd.concat([baseline[baseline.year.eq(year)],daily],ignore_index=True)
            daily=daily.sort_values(["scenario","date"])
            daily["unified_reward_step"]=-1.1*daily.irrigation_executed_mm-.79*daily.nitrogen_executed_kg_ha
            for _,idx in daily.groupby("scenario").groups.items():
                positions=list(idx)
                daily.loc[positions[-1],"unified_reward_step"]+=.158*daily.loc[positions[-1],"grain_yield_kg_ha"]
                daily.loc[positions,"unified_cumulative_reward"]=daily.loc[positions,"unified_reward_step"].cumsum()
            daily.to_csv(tables/f"{site}_{year}_five_scenario_daily_corrected_20261119.csv",index=False)
            path=layout.plot_year(daily,year,figs)
            index.append(dict(site=site,seed=seed,year=year,figure=str(path.relative_to(root))))
        fig,axes=plt.subplots(5,1,figsize=(13,12),sharex=True)
        for ax,(metric,label) in zip(axes,metrics.items()):
            for j,scenario in enumerate(layout.SCENARIOS):
                part=combined[combined.scenario.eq(scenario)].set_index("year").loc[range(2014,2024)]
                ax.bar(np.arange(10)+(j-2)*.16,part[metric],width=.15,label=scenario)
            ax.set_ylabel(label);ax.grid(axis="y",alpha=.2)
        axes[-1].set_xticks(range(10),range(2014,2024))
        fig.suptitle(f"{site} SAC seed {seed} | annual five-scenario comparison")
        fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.96),ncol=3,fontsize=8)
        fig.tight_layout(rect=(0,0,1,.91))
        fig.savefig(figs/f"{site}_seed{seed}_annual_corrected_20261119.png",dpi=125)
        plt.close(fig)
        print(site,seed,flush=True)
pd.concat(annual,ignore_index=True).to_csv(out/"sac_8seed_seasons_corrected_20261119.csv",index=False)
pd.DataFrame(index).to_csv(out/"sac_8seed_figure_index_20261119.csv",index=False)


