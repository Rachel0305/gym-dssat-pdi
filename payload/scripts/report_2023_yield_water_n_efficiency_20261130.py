"""Report existing verified 2023 metrics; no replay or training."""
from pathlib import Path
import json,html,hashlib
import pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'results/original_7_14_all_sites_models_10years_20261130/daily_comparisons_2023'
src=O/'paired_metrics_2023.csv';d=pd.read_csv(src);assert len(d)==20 and not d.duplicated(['site','method']).any()
for arm in ['original','assisted']:
 assert ((d[f'{arm}_yield_kg_ha']/(10*d[f'{arm}_ETCP'])-d[f'{arm}_WP_ET']).abs()<1e-10).all()
 n=d[f'{arm}_nitrogen'];v=n.gt(0);assert ((d.loc[v,f'{arm}_yield_kg_ha']/n[v]-d.loc[v,f'{arm}_PFP_N']).abs()<1e-10).all();assert d.loc[~v,f'{arm}_PFP_N'].isna().all()
metrics=['yield_kg_ha','irrigation','nitrogen','ETCP','WP_ET','PFP_N']
for k in metrics:d[k+'_change_pct']=100*(d['assisted_'+k]/d['original_'+k].where(d['original_'+k]>0)-1)
cols={'site':'站点','method':'模型','seed':'seed','step':'checkpoint','original_yield_kg_ha':'原产量_kg_ha','assisted_yield_kg_ha':'辅助产量_kg_ha','yield_kg_ha_change_pct':'产量变化_pct','original_irrigation':'原灌溉_mm','assisted_irrigation':'辅助灌溉_mm','irrigation_change_pct':'灌溉变化_pct','original_nitrogen':'原施氮_kg_ha','assisted_nitrogen':'辅助施氮_kg_ha','nitrogen_change_pct':'施氮变化_pct','original_ETCP':'原ETCP_mm','assisted_ETCP':'辅助ETCP_mm','original_WP_ET':'原WP_ET_kg_m3','assisted_WP_ET':'辅助WP_ET_kg_m3','WP_ET_change_pct':'WP_ET变化_pct','original_PFP_N':'原PFP_N_kg_kg','assisted_PFP_N':'辅助PFP_N_kg_kg','PFP_N_change_pct':'PFP_N变化_pct','joint_pass':'产量不降且水氮不增'}
full=d.sort_values(['site','method'])[list(cols)].rename(columns=cols);full.to_csv(O/'2023产量水氮效率完整指标.csv',index=False,encoding='utf-8-sig')
summaries=[]
for method in ['PPO','R3','A2C','DQN','全部20组']:
 g=d if method=='全部20组' else d[d.method==method];row=dict(method=method,pairs=len(g),PFP_N_pairs=int(g[['original_PFP_N','assisted_PFP_N']].notna().all(axis=1).sum()),joint_pass_pairs=int(g.joint_pass.sum()))
 for k in metrics:
  z=g[['original_'+k,'assisted_'+k]].dropna();before=z.iloc[:,0].mean();after=z.iloc[:,1].mean();row.update({k+'_before_mean':before,k+'_after_mean':after,k+'_mean_change_pct':100*(after/before-1) if before>0 else None})
 summaries.append(row)
s=pd.DataFrame(summaries);s.to_csv(O/'2023分模型产量效率汇总.csv',index=False,encoding='utf-8-sig')
display=pd.DataFrame([{'模型':x['method'],'产量kg/ha：前→后':f'{x["yield_kg_ha_before_mean"]:.1f} → {x["yield_kg_ha_after_mean"]:.1f}','产量变化%':round(x['yield_kg_ha_mean_change_pct'],3),'灌溉mm：前→后':f'{x["irrigation_before_mean"]:.1f} → {x["irrigation_after_mean"]:.1f}','WP_ET kg/m³：前→后':f'{x["WP_ET_before_mean"]:.4f} → {x["WP_ET_after_mean"]:.4f}','WP_ET变化%':round(x['WP_ET_mean_change_pct'],3),'PFP_N kg/kg：前→后':f'{x["PFP_N_before_mean"]:.3f} → {x["PFP_N_after_mean"]:.3f}','PFP_N变化%':round(x['PFP_N_mean_change_pct'],3),'PFP_N有效样本':x['PFP_N_pairs'],'联合达标':f'{x["joint_pass_pairs"]}/{x["pairs"]}'} for x in summaries])
note='产量与效率均来自已有20组实际完整回放，没有重新计算DSSAT。WP_ET = 籽粒产量(kg/ha) / [10 × ETCP(mm)]，单位kg/m³；ETCP来自匹配Summary.OUT。PFP_N = 籽粒产量 / 施氮量，单位kg/kg，是氮肥偏生产力，不是氮回收率或农学效率。HL-DQN施氮为0，PFP_N不定义；DQN均值用其余4站，整体用19组。'
limits='均值为配对样本等权算术均值，变化率为后均值/前均值−1；并非各站变化率的平均，也不是实际区域面积加权效益。不能将减少灌溉等同WP_ET提高，因为后者分母是实际蒸散。减氮减产也可能提高PFP_N，必须与产量和投入一起判断。只比较固定代表策略的2023年结果，不作多种子或跨年泛化。'
case=d[(d.site=='LC')&(d.method=='PPO')].iloc[0];sy=d[(d.site=='SY')&(d.method=='R3')].iloc[0]
examples=f'LC–PPO：产量{case.original_yield_kg_ha:.1f}→{case.assisted_yield_kg_ha:.1f} kg/ha（+{case.yield_change_pct:.2f}%），灌溉{case.original_irrigation:g}→{case.assisted_irrigation:g} mm，WP_ET {case.original_WP_ET:.3f}→{case.assisted_WP_ET:.3f}，PFP_N {case.original_PFP_N:.2f}→{case.assisted_PFP_N:.2f}，是明确的增产节水案例。SY–R3：PFP_N提高{sy.PFP_N_change_pct:.2f}%，同时产量下降{abs(sy.yield_change_pct):.2f}%、氮投入{sy.original_nitrogen:g}→{sy.assisted_nitrogen:g} kg/ha，不能据效率提高就称保产成功。'
page='<!doctype html><meta charset="utf-8"><title>2023产量与水氮效率</title><style>body{font:16px Arial;line-height:1.7;max-width:1500px;margin:25px auto;padding:0 20px}table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ccc;padding:6px}.scroll{overflow-x:auto}</style><h1>2023产量与水氮利用指标：辅助前后</h1><p>'+html.escape(note)+'</p><p>'+html.escape(limits)+'</p><p><a href="2023产量水氮效率完整指标.csv">完整指标CSV</a> · <a href="2023分模型产量效率汇总.csv">分模型汇总CSV</a> · <a href="index.html">逐日图集</a></p><h2>分模型均值</h2><div class="scroll">'+display.to_html(index=False)+'</div><h2>案例解读</h2><p>'+html.escape(examples)+'</p><h2>20组完整指标</h2><div class="scroll">'+full.round(4).to_html(index=False,na_rep='不定义')+'</div>'
(O/'yield_water_n_efficiency_2023.html').write_text(page,encoding='utf-8')
audit=dict(status='PASS',pairs=20,WP_ET_formula_checked=True,PFP_N_formula_checked=True,PFP_N_valid_pairs=19,source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),new_replays=0)
(O/'efficiency_metric_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8');print(json.dumps(summaries,ensure_ascii=True));print(audit)
