from pathlib import Path
import pandas as pd
import json,zipfile,re
R=Path(__file__).resolve().parents[1];B=R/'results/all_models_best_checkpoint_three_sets_20261129';B.mkdir(exist_ok=True)
d=pd.read_csv(B/'checkpoint_inventory.csv').fillna({'regime':''})
# A registry model folder can contain other seeds. Match the registered filename prefix.
reg=pd.read_csv(R/'results/all_seed_diagnosis_075_20261029_attempt02/historical_augmented_model_identity_80.csv')
parts=[d[d.method!='PPO']]
for x in reg.itertuples():
 path=x.matched_path.replace('\\','/');q=d[(d.method=='PPO')&(d.site==x.site)&(d.regime==x.regime)&(d.seed==x.seed)].copy()
 name=Path(path).name
 if '_ckpt' in name:q=q[q.model.map(lambda p:Path(p).name.startswith(name.split('_ckpt')[0]+'_ckpt'))]
 parts.append(q)
# Completed additional YC historical seeds belong to the established PPO pool.
extra=[]
for seed in range(8,16):
 for p in (R/'2V02/results/yc_historical_seed8_15_20261101/training/historical'/f'ppo_seed_{seed}'/'models').glob('*.zip'):
  try:
   with zipfile.ZipFile(p) as z:step=int(json.loads(z.read('data'))['num_timesteps'])
  except Exception:continue
  extra.append(dict(method='PPO',site='YC',regime='historical',seed=seed,step=step,model=p.relative_to(R).as_posix(),evaluated_years='[]',full_ten_years=False))
d=pd.concat([*parts,pd.DataFrame(extra)],ignore_index=True);rows=[]
for key,g in d.groupby(['method','site','regime','seed'],dropna=False):
 g=g[g.step>0].copy();g['step']=g.step.astype(int)
 for stage,target in [('25k',25000),('50k',50000),('75k',75000),('final',int(g.step.max()))]:
  g['distance']=(g.step-target).abs();x=g.sort_values(['distance','step','model']).iloc[0].to_dict();x.update(stage=stage,target_step=target);rows.append(x)
q=pd.DataFrame(rows).drop(columns=['distance']);q['regime']=q.regime.fillna('');q['policy_id']=[f'{m}_{s}_{r or "base"}_s{int(seed)}_{stage}_{int(step)}' for m,s,r,seed,stage,step in zip(q.method,q.site,q.regime,q.seed,q.stage,q.step)]
q.to_csv(B/'four_stage_candidates.csv',index=False)
(B/'protocol.md').write_text('四阶段（最邻近25k/50k/75k及最后保存步数），同一模型池每种子/训练域各阶段比较；PPO历史/天气扩增池按原模型登记，YC增加已完成seed8-15。其他模型11个正式种子。先按多年均值Expert产量不降低、水氮不超排序，再多年均产、低投入成本、步数及种子确定排序。每种子/训练域取最佳checkpoint，再每站每模型取8个；不达标补足时明确标记。代表策略取Top8同一排序首位，用相同策略绘制十年图与2023七情景图，不按单年重新挑选。FQ排除2018，不用修复天气冒充原始年；其余2014-2023。全部为事后展示，非独立验证。仅评估不训练，串行单线程，有烟雾门禁与断点进度。',encoding='utf-8')
print(q.groupby(['method','site']).size().to_string());print('POLICIES',len(q),'UNIQUE_MODELS',q.model.nunique())
