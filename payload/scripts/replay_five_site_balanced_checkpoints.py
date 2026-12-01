import json
import shutil
import sys
from pathlib import Path

import pandas as pd

root=Path.cwd()
out=root/"results/five_site_selected_policy_comparison"
source=root/"results/literature_ppo_sac_five_scenario/scripts/build_figures.py"
ns={"__file__":str(source)}
exec(compile(source.read_text(encoding="utf-8").split("provenance=[];")[0],str(source),"exec"),ns)
engine,batch,CONFIGS,layout=[ns[k] for k in ("engine","batch","CONFIGS","layout")]
from strict_maskable_dqn_040 import StrictMaskableDQN
from run_yc_fq_lc_site_specific_stage_maskable_ppo_027_07 import summary_row, num

def configure(site,dest):
    cfg=json.loads((root/"configs"/(CONFIGS[site]+".json")).read_text())
    station=cfg["station_code"]
    engine.SITES=[station]
    batch.SITE_NAMES[station]=site
    engine.BINARY_IRRIGATION_LEVELS=cfg["actions"]["irrigation_levels_mm"]
    engine.BINARY_NITROGEN_LEVELS=cfg["actions"]["nitrogen_levels_kg_ha"]
    suffix="_lowIC_manual" if cfg["input_profile"]=="lowIC" else ""
    engine.ppo_safe_rendering.MULTISITE_INPUT_ROOT=root/"DSSAT_auto_validation"/("multisite_new_cultivar_inputs_013"+suffix)
    engine.patch_base_module(dest,dest/"record.md",0,[])
    config=engine.load_config()
    env_config=batch.direct_ppo.build_env_config(config,batch.build_selection(batch.load_split()))
    layout.STATION=station
    layout.SITE=site
    return station,config,env_config

def cached(method,site,seed,step,year):
    if method not in ("PPO","SAC","A2C") or step!=(100000 if method=="SAC" else 100080):
        return None
    base=root/"results/literature_ppo_sac_five_scenario"
    if method=="A2C":
        base=root/"experiments/five_site_masked_a2c_8seed/five_scenario"
    dest=base/method/site/f"seed_{seed:02d}"
    daily=dest/"tables"/f"{site}_{year}_five_scenario_daily.csv"
    if not daily.exists():
        return None
    d=pd.read_csv(daily)
    return d[d.scenario.eq("rl_candidate")].copy(),dest/"snapshots"/str(year)

for row in pd.read_csv(out/(sys.argv[1] if len(sys.argv)>1 else "shortlist.csv")).itertuples():
    method,site,seed,step=row.method,row.site,int(row.seed),int(row.step)
    dest=out/"replays"/site/method/f"{step}_{seed}"
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/"seasons.csv").exists():
        continue
    station,config,env_config=configure(site,dest)
    model=None
    seasons=[]
    for year in range(2014,2024):
        snap=dest/str(year)
        snap.mkdir(exist_ok=True)
        done_file=snap/"season.json"
        if done_file.exists():
            seasons.append(json.loads(done_file.read_text()))
            continue
        cache=cached(method,site,seed,step,year)
        if cache:
            d,raw_path=cache
        else:
            if model is None:
                if method=="DQN":
                    model,actual=StrictMaskableDQN.load(root/row.model)
                    assert actual==step
                else:
                    cls={"A2C":ns["MaskablePPO"],"PPO":ns["MaskablePPO"],"R3":ns["MaskablePPO"],"SAC":ns["ResumableSAC"]}.get(method)
                    model=cls.load(root/row.model,device="cpu")
            env=batch.base.make_env(config,env_config,station,year,seed,
                                    f"balance_{method}_{site}_{seed}_{step}_{year}",evaluation=True)
            try:
                obs,_=env.reset()
                done=False
                while not done:
                    mask=env.action_masks()
                    if method=="DQN":
                        action=model.select_action(obs,mask,step,deterministic=True)
                    else:
                        action=int(model.predict(obs,action_masks=mask,deterministic=True)[0])
                    obs,_,done,truncated,_=env.step(action)
                    assert not truncated
                raw=ns["snapshot_from_env"](env)
                for name in ["Weather.OUT","PlantGro.OUT","SoilWat.OUT","MgmtEvent.OUT","Summary.OUT"]:
                    shutil.copyfile(raw/name,snap/name)
            finally:
                env.close()
            clean=snap/"last_run"
            clean.mkdir(exist_ok=True)
            for name in ["Weather.OUT","PlantGro.OUT","SoilWat.OUT","MgmtEvent.OUT"]:
                content=(snap/name).read_text(encoding="latin-1")
                marker=content.rfind("*DSSAT Cropping System Model")
                assert marker>=0
                (clean/name).write_text(content[marker:],encoding="latin-1")
            d=layout.daily_from_snapshot(clean,year,"rl_candidate")
            raw_path=snap
        d=d.sort_values("date")
        y=float(d.grain_yield_kg_ha.iloc[-1])
        i=float(d.irrigation_executed_mm.sum())
        n=float(d.nitrogen_executed_kg_ha.sum())
        sr,_,_=summary_row(raw_path,y,i,n)
        t=float(num(sr,"ETCP"))
        assert t>0
        item=dict(site=site,method=method,seed=seed,step=step,year=year,yield_kg_ha=y,
                  irrigation_mm=i,nitrogen_kg_ha=n,ETCP_mm=t,WP_ET_kg_m3=y/(10*t),
                  PFP_N_kg_kg=y/n if n else None,model=row.model)
        d.to_csv(snap/"daily.csv",index=False)
        done_file.write_text(json.dumps(item))
        seasons.append(item)
    pd.DataFrame(seasons).to_csv(dest/"seasons.csv",index=False)
    print(site,method,seed,step,flush=True)


