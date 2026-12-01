from pathlib import Path
import numpy as np
import pandas as pd
p=Path("results/seed_sensitivity_ppo_top8_20261120")
d=pd.read_csv(p/"input_cost_by_seed.csv")
cols=["yield_kg_ha","irrigation_mm","nitrogen_kg_ha"]
methods=["R3","PPO Top 8","A2C","SAC","Expert"]
rng=np.random.default_rng(20261120)
rows=[]
for site,g in d.groupby("site"):
    x=g.groupby("method")[cols].mean().loc[methods].to_numpy()
    x=x/np.linalg.norm(x,axis=0)
    x*=np.array([1,-1,-1])
    w=rng.dirichlet([1,1,1],size=50000)
    z=x[None,:,:]*w[:,None,:]
    good=np.linalg.norm(z-z.max(axis=1,keepdims=True),axis=2)
    bad=np.linalg.norm(z-z.min(axis=1,keepdims=True),axis=2)
    ranks=np.argsort(np.argsort(-(bad/(good+bad)),axis=1),axis=1)+1
    for j,m in enumerate(methods):
        rows.append(dict(site=site,method=m,**{f"rank_{i}_pct":100*(ranks[:,j]==i).mean() for i in range(1,6)}))
r=pd.DataFrame(rows)
r.to_csv(p/"smaa_topsis_weight_only_pilot.csv",index=False)
print(r.pivot(index="site",columns="method",values="rank_1_pct").round(1))
