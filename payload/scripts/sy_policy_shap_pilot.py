from pathlib import Path
import math
import numpy as np
import pandas as pd
import torch

root = Path.cwd()
dest = root / "results/sy_policy_shap_pilot_20261120"
dest.mkdir(parents=True, exist_ok=True)
runner = root / "scripts/replay_five_site_balanced_checkpoints.py"
ns = {"__file__": str(runner)}
exec(compile(runner.read_text().split("for row in pd.read_csv")[0], str(runner), "exec"), ns)
station, config, env_config = ns["configure"]("SY", dest)
batch = ns["batch"]
base = root / "results/five_site_selected_policy_comparison"
chosen = pd.read_csv(base/"annual_site_panels_case_overlap_yc_sac_final/case_checkpoint_selection.csv").query("site == 'SY'")
candidates = pd.concat([pd.read_csv(base/name) for name in ("shortlist.csv","shortlist_sac_screen.csv")]).drop_duplicates(["site","method","seed","step"])
chosen = chosen.merge(candidates[["site","method","seed","step","model"]],validate="one_to_one")
assert len(chosen)==4
models = {}
states = []
for r in chosen.itertuples():
    cls = ns["ns"]["ResumableSAC" if r.method=="SAC" else "MaskablePPO"]
    model = models[r.method] = cls.load(root/r.model,device="cpu")
    env = batch.base.make_env(config,env_config,station,2023,int(r.seed),f"shap_{r.method}",evaluation=True)
    try:
        obs,_ = env.reset()
        grid = np.array([[a["amir"],a["anfer"]] for a in env.grid])
        from audit_sya_lowIC_04215_policy_input_sensitivity_043_01 import first_name_list, expand_observation_names
        names,_ = expand_observation_names(first_name_list(env)[0], np.asarray(obs).size)
        assert len(names)==np.asarray(obs).size,(names,np.asarray(obs).shape)
        for _ in range(260):
            mask=env.action_masks()
            action,_=model.predict(obs,action_masks=mask,deterministic=True)
            states.append((r.method,env._dap(),np.asarray(obs).copy().ravel(),mask.copy(),int(action)))
            obs,_,done,trunc,_=env.step(action)
            assert not trunc
            if done: break
        else: raise RuntimeError("season did not end")
    finally:
        env.close()
print(names,flush=True)
groups = {}
for j,name in enumerate(names):
    key = ("Weather" if name in {"rain","srad","tmax","tmin","tav","co2"} else
           "Water state and history" if name in {"swfac","turfac","sw","es","ep","totir","swtd","sw1","sw2"} or name.startswith("sw") else
           "Nitrogen state and history" if name in {"nstres","totapn","cumsumfert","nup","tnup","sno3","snh4"} or "no3" in name or "nh4" in name else
           "Crop stage and other state")
    groups.setdefault(key,[]).append(j)
chosen.to_csv(dest/"policy_manifest.csv",index=False)
pd.DataFrame([(key,names[j]) for key,ids in groups.items() for j in ids],columns=["group","feature"]).to_csv(dest/"feature_groups.csv",index=False)
values=np.stack([s[2] for s in states])
masks=np.stack([s[3] for s in states])
def probability(method, obs, mask):
    model=models[method]
    with torch.no_grad():
        if method=="SAC":
            prob=model._distribution(torch.as_tensor(obs,dtype=torch.float32),torch.as_tensor(mask))[0].numpy()
        else:
            tensor,_=model.policy.obs_to_tensor(obs)
            prob=model.policy.get_distribution(tensor,action_masks=np.broadcast_to(mask,(len(obs),len(mask))).copy()).distribution.probs.cpu().numpy()
    assert np.allclose(prob.sum(1),1) and np.all(prob[:,~mask]<1e-7)
    return prob
n=len(groups)
rng=np.random.default_rng(20261120)
rows=[]
checks=[]
for i,(origin,dap,obs,mask,action) in enumerate(states):
    prob=probability(origin,obs[None,:],mask)[0]
    assert np.isclose(prob[action],prob.max(),atol=1e-7)
    same=np.flatnonzero((masks==mask).all(1)&(np.abs(np.array([s[1] for s in states])-dap)<=21)&(np.arange(len(states))!=i))
    if len(same)<4: continue
    background=values[rng.choice(same,min(8,len(same)),replace=False)]
    hybrids=np.broadcast_to(background,(2**n,*background.shape)).copy()
    for subset in range(2**n):
        for bit,ids in enumerate(groups.values()):
            if subset & (1<<bit):
                hybrids[subset][:,ids]=obs[ids]
    for method in models:
        prob=probability(method,hybrids.reshape(-1,len(names)),mask)
        for k,target in enumerate(["Irrigation","Nitrogen"]):
            active=grid[:,k]>0
            if not (mask&active).any(): continue
            v=prob[:,active].sum(1).reshape(2**n,len(background)).mean(1)
            phi=[]
            for bit,key in enumerate(groups):
                contribution=sum((v[s|(1<<bit)]-v[s])/(n*math.comb(n-1,s.bit_count()))
                                 for s in range(2**n) if not s&(1<<bit))
                phi.append(contribution)
                rows.append(dict(state=i,origin=origin,dap=dap,method=method,target=target,group=key,shap=contribution,probability=v[-1]))
            assert abs(sum(phi)-(v[-1]-v[0]))<1e-6
    checks.append(i)
assert rows
pd.DataFrame(rows).to_csv(dest/"grouped_shap.csv",index=False)
np.savez_compressed(dest/"policy_inputs.npz",observations=values,masks=masks,actions=[s[4] for s in states],dap=[s[1] for s in states],origins=[s[0] for s in states],features=names,grid=grid)
print("states",len(states),"attributed",len(checks),flush=True)

