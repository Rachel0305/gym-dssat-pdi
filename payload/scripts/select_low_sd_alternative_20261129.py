import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import milp,Bounds,LinearConstraint
R=Path(__file__).resolve().parents[1];B=R/'results/all_models_best_checkpoint_three_sets_20261129/revision_fq2018_layout_stability'
allc=pd.read_csv(B/'baseline/all_checkpoints_ranked.csv',keep_default_na=False);base=pd.read_csv(B/'baseline/selected_top8.csv',keep_default_na=False)
selected=[];stats=[]
for (method,site),pool in allc.groupby(['method','site']):
 pool=pool.reset_index(drop=True);orig=base[(base.method==method)&(base.site==site)];assert len(orig)==8
 y=pool.yield_kg_ha.to_numpy();qual=pool.expert_pass.astype(int).to_numpy();n=len(pool);floor=.95*orig.yield_kg_ha.mean();minimum_pass=int(orig.expert_pass.sum())
 identities=pool.regime.astype(str)+'_'+pool.seed.astype(str);unique=identities.unique();A=[np.ones(n),y,qual];lo=[8,8*floor,minimum_pass];hi=[8,np.inf,np.inf]
 for key in unique:A.append((identities==key).astype(float).to_numpy());lo.append(0);hi.append(1)
 constraint=LinearConstraint(np.array(A),np.array(lo),np.array(hi));best=orig.copy();best_sd=orig.yield_kg_ha.std(ddof=1)
 centers=np.unique(np.r_[np.quantile(y,np.linspace(0,1,31)),orig.yield_kg_ha.mean()]);solves=0
 for center in centers:
  result=milp(c=((y-center)/1000)**2,integrality=np.ones(n),bounds=Bounds(np.zeros(n),np.ones(n)),constraints=constraint,options={'time_limit':2.0,'mip_rel_gap':1e-6})
  solves+=1
  if result.x is None:continue
  take=pool[result.x>.5].copy()
  if len(take)!=8 or take.yield_kg_ha.mean()<floor-1e-6 or take.expert_pass.sum()<minimum_pass:continue
  sd=take.yield_kg_ha.std(ddof=1)
  if sd<best_sd-1e-6:best=take;best_sd=sd
 best=best.sort_values(['expert_pass','yield_kg_ha','input_cost','step','regime','seed'],ascending=[False,False,True,True,True,True]).copy();best['rank']=range(1,9);selected.append(best)
 stats.append(dict(method=method,site=site,n=8,baseline_mean=orig.yield_kg_ha.mean(),alternative_mean=best.yield_kg_ha.mean(),mean_change_pct=100*(best.yield_kg_ha.mean()/orig.yield_kg_ha.mean()-1),baseline_SD=orig.yield_kg_ha.std(ddof=1),alternative_SD=best_sd,SD_reduction_pct=100*(1-best_sd/orig.yield_kg_ha.std(ddof=1)) if orig.yield_kg_ha.std(ddof=1)>0 else 0,baseline_qualified=minimum_pass,alternative_qualified=int(best.expert_pass.sum()),changed_policies=len(set(best.policy_id)-set(orig.policy_id)),milp_centers=solves))
 print(method,site,'SD',orig.yield_kg_ha.std(ddof=1),'->',best_sd,flush=True)
pd.concat(selected).to_csv(B/'low_sd_selected_top8.csv',index=False);pd.DataFrame(stats).to_csv(B/'low_sd_tradeoffs.csv',index=False)
