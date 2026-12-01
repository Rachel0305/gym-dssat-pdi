from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path.cwd()
source = root/"results/sy_policy_shap_pilot_20261120"
out = root/"results/sy_policy_response_pilot_20261120"
saved = np.load(source/"policy_inputs.npz")
values, masks, grid, dap = (saved[k] for k in ("observations","masks","grid","dap"))
names = saved["features"].tolist()
script = root/"scripts/sy_policy_shap_pilot.py"
code = script.read_text(encoding="utf-8-sig")
# Reuse the exact policy loaders and probability function, with saved states.
prefix = code[:code.index("station, config, env_config")]
prefix = prefix.replace('results/sy_policy_shap_pilot_20261120','results/sy_policy_response_pilot_20261120')
exec(compile(prefix,str(script),"exec"))
import torch
chosen = pd.read_csv(source/"policy_manifest.csv")
models = {}
for r in chosen.itertuples():
    cls = ns["ns"]["ResumableSAC" if r.method=="SAC" else "MaskablePPO"]
    models[r.method] = cls.load(root/r.model,device="cpu")
exec(code[code.index("def probability("):code.index("n=len(groups)")])
groups = pd.read_csv(source/"feature_groups.csv").groupby("group").feature.apply(lambda s:[names.index(x) for x in s])
methods = ["R3","PPO","A2C","SAC"]
colors = ["#28965a","#a52d72","#a87100","#376d9a"]
mask_code = np.array(["".join(map(str,m.astype(int))) for m in masks])
rng = np.random.default_rng(20261120)
curves, switches, checks = [], [], []
for k,(target,feature) in enumerate([("Irrigation","swfac"),("Nitrogen","nstres")]):
    active = grid[:,k]>0
    eligible = (masks & active).any(1) & (masks & ~active).any(1)
    common = pd.Series(mask_code[eligible]).value_counts().index[0]
    def gap(p, m):
        return p[:,m&active].max(1)-p[:,m&~active].max(1)
    for key in np.unique(mask_code[eligible]):
        ids = np.flatnonzero(eligible & (mask_code==key))
        mask = masks[ids[0]]
        pairs = [(i,int(rng.choice(near))) for i in ids
                 if len(near:=ids[(ids!=i)&(abs(dap[ids]-dap[i])<=21)])]
        for method in methods:
            p = probability(method,values[ids],mask)
            margins = gap(p,mask)
            predicted = active[p.argmax(1)]
            assert np.all(predicted[margins!=0] == (margins[margins!=0]>0))
            own = saved["origins"][ids]==method
            if own.any():
                original = saved["actions"][ids[own]]
                assert np.allclose(p[own,original],p[own].max(1),atol=1e-7)
            checks.extend(dict(target=target,method=method,state=i,margin_pp=100*v,operate=bool(a))
                          for i,v,a in zip(ids,margins,predicted))
            if key==common:
                curves.extend(dict(target=target,method=method,state=i,stress=values[i,names.index(feature)],margin_pp=100*v)
                              for i,v in zip(ids,margins))
            if not pairs: continue
            a,b = np.array(pairs).T
            original = active[probability(method,values[a],mask).argmax(1)]
            for group,cols in groups.items():
                modified=values[a].copy()
                modified[:,cols]=values[b][:,cols]
                after=active[probability(method,modified,mask).argmax(1)]
                switches.extend(dict(target=target,method=method,group=group,state=i,donor=j,switched=bool(v))
                                for i,j,v in zip(a,b,original!=after))
c=pd.DataFrame(curves)
s=pd.DataFrame(switches)
pd.DataFrame(checks).to_csv(out/"decision_margins.csv",index=False)
c.to_csv(out/"response_points.csv",index=False)
s.to_csv(out/"perturbation_pairs.csv",index=False)
summary=s.groupby(["target","group","method"]).switched.agg(["sum","count","mean"])
summary.to_csv(out/"switch_summary.csv")
fig,axes=plt.subplots(1,2,figsize=(10,4))
for ax,(target,g) in zip(axes,c.groupby("target")):
    ax.axhline(0,color=".4",ls="--",lw=1)
    for method,color in zip(methods,colors):
        v=g[g.method.eq(method)].copy()
        ax.scatter(v.stress,v.margin_pp,s=10,alpha=.18,color=color)
        edges=np.unique(v.stress.quantile(np.linspace(0,1,6)))
        if len(edges)>1:
            v["bin"]=pd.cut(v.stress,edges,include_lowest=True)
            med=v.groupby("bin",observed=True)[["stress","margin_pp"]].median()
            ax.plot(med.stress,med.margin_pp,"o-",ms=4,color=color,label=method)
        else:
            ax.plot([],[],color=color,label=method)
    ax.set(title=f"{target} | n={g.state.nunique()}",xlabel="Water stress (SWFAC)" if target=="Irrigation" else "Nitrogen stress (NSTRES)",ylabel="Operation margin (percentage points)")
    ax.grid(alpha=.15)
fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=4,frameon=False)
fig.tight_layout(rect=(0,0,1,.9))
for ext in ("png","pdf"): fig.savefig(out/f"response_curves.{ext}",dpi=180)
plt.close(fig)
mat=(100*summary["mean"]).unstack("method").loc[:,methods]
fig,ax=plt.subplots(figsize=(8,4))
im=ax.imshow(mat,aspect="auto",cmap="Blues",vmin=0)
ax.set_xticks(range(4),methods)
ax.set_yticks(range(len(mat)),[f"{t} | {g}" for t,g in mat.index])
for i,row in enumerate(mat.to_numpy()):
    for j,v in enumerate(row):
        ax.text(j,i,f"{v:.1f}%",ha="center",va="center",color="white" if v>mat.to_numpy().max()*.65 else "black")
fig.colorbar(im,ax=ax,label="Action switches (%)")
fig.tight_layout()
for ext in ("png","pdf"): fig.savefig(out/f"perturbation_switches.{ext}",dpi=180)
print(c.groupby(["target","method"]).margin_pp.agg(["size","min","max"]).round(2))
print(mat.round(1))
