from pathlib import Path
import pandas as pd

out=Path("results/five_site_selected_policy_comparison")
out.mkdir(exist_ok=True)
runs={"PPO":"five_site_literature_maskableppo/runs","SAC":"five_site_literature_sac/runs",
      "A2C":"five_site_masked_a2c_8seed/runs","R3":"five_site_masked_r3/runs/r3",
      "DQN":"yc_literature_dqn/runs"}
data=[]
for method,location in runs.items():
    for run in Path("experiments",location).glob("*/*"):
        if not run.is_dir() or not run.name.isdecimal():
            continue
        paths=[*run.glob("*/validation.csv"),run/"checkpoint_replay.csv"]
        for path in paths:
            if not path.is_file():
                continue
            frame=pd.read_csv(path)
            for row in frame[frame.run_status.eq("ok")].itertuples():
                model=Path(row.model_path)
                if not model.is_file():
                    continue
                data.append(dict(site=run.parent.name,method=method,seed=int(run.name),step=row.checkpoint_step,
                    year=row.year,grain=row.final_grnwt,irrigation=row.total_irrigation,nitrogen=row.total_n,
                    model=model.as_posix(),source=path.as_posix()))
for method in ("SAC","DQN"):
    path=Path(f"results/yc_sac_dqn_checkpoint_collapse_20261115/{method}_screen.csv")
    for row in pd.read_csv(path).itertuples():
        data.append(dict(site="YC",method=method,seed=1,step=row.step,year=row.year,
             grain=row.yield_kg_ha,irrigation=row.irrigation_mm,nitrogen=row.nitrogen_kg_ha,
             model=Path(row.model).as_posix(),source=path.as_posix()))
df=pd.DataFrame(data)
key=["site","method","seed","step"]
df=df.drop_duplicates(key+["year"],keep="first")
df["score"]=.158*df.grain-1.10*df.irrigation-.79*df.nitrogen
df.to_csv(out/"candidate_season_evidence.csv",index=False)
paired=df[df.year.isin([2014,2018])]
s=paired.groupby(key+["model"],as_index=False).agg(years=("year","nunique"),score=("score","mean"),grain=("grain","mean"))
s=s[s.years.eq(2)].sort_values(["site","method","score","step","seed"],ascending=[True,True,False,True,True])
s.to_csv(out/"candidate_ranking.csv",index=False)
w=s.drop_duplicates(["site","method"])
w.to_csv(out/"selected_checkpoints.csv",index=False)
print(w.drop(columns="model").to_string(index=False))
