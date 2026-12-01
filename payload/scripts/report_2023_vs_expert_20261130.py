"""Compare both frozen-policy arms with the established 2023 Expert baseline."""
from pathlib import Path
import json,hashlib,html
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[1];O=R/'results/original_7_14_all_sites_models_10years_20261130/daily_comparisons_2023'
pairs=pd.read_csv(O/'paired_metrics_2023.csv');assert len(pairs)==20
prior=pd.read_csv(R/'results/ppo_top8_expert_paired_2014_2023.csv');prior=prior[prior.year==2023]
experts=[];rows=[];sources=[]
for site in ['HL','FQ','LC','SY','YC']:
 base=R/f'results/joint_ppo_daily_five_scenario_seed0-3_20261106/{site}/seed_00/tables';sp=base/f'{site}_five_scenario_season_summary.csv';dp=base/f'{site}_five_scenario_daily.csv';cp=R/f'results/top8_all_four_three_sets_20261128/case_year_panels_2023/{site}_2023_daily.csv'
 summary=pd.read_csv(sp);e=summary[(summary.year==2023)&(summary.scenario=='official_extension_expert')];assert len(e)==1;e=e.iloc[0]
 dy=pd.read_csv(dp);dy=dy[(dy.year==2023)&(dy.scenario=='official_extension_expert')].sort_values('date').reset_index(drop=True);case=pd.read_csv(cp);case=case[case.policy=='official_extension_expert'].sort_values('date').reset_index(drop=True)
 assert len(case)==len(dy)
 for k in ['irrigation_executed_mm','nitrogen_executed_kg_ha','rainfall_mm']:assert np.allclose(case[k],dy[k])
 y,i,n,et=map(float,[e.grain_yield_kg_ha,e.actual_irrigation_mm,e.actual_nitrogen_kg_ha,e.etcp_mm]);assert et>0 and n>0
 p=prior[prior.site==site][['expert_yield','expert_irrigation','expert_n']].drop_duplicates();assert len(p)==1 and np.allclose(p.iloc[0].to_numpy(float),[y,i,n])
 event_i=float(dy.irrigation_executed_mm.sum());assert abs(event_i-i)<=.51 and abs(float(dy.nitrogen_executed_kg_ha.sum())-n)<1e-6
 expert=dict(site=site,year=2023,yield_kg_ha=y,irrigation_mm=i,nitrogen_kg_ha=n,ETCP_mm=et,WP_ET=y/(10*et),PFP_N=y/n,event_irrigation_mm=event_i,summary_source=str(sp.relative_to(R)),snapshot_source=e.snapshot_path);experts.append(expert)
 for f in [sp,dp,cp]:sources.append(dict(path=str(f.relative_to(R)),sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
 for row in pairs[pairs.site==site].itertuples():
  out=dict(site=site,method=row.method,seed=row.seed,checkpoint=row.step,expert_yield=y,expert_I=i,expert_N=n,expert_WP_ET=expert['WP_ET'],expert_PFP_N=expert['PFP_N'])
  for arm in ['original','assisted']:
   yy=getattr(row,arm+'_yield_kg_ha');ii=getattr(row,arm+'_irrigation');nn=getattr(row,arm+'_nitrogen');wp=getattr(row,arm+'_WP_ET');pf=getattr(row,arm+'_PFP_N')
   passed=bool(yy>=y and ii<=i and nn<=n);event_pass=bool(yy>=y and ii<=event_i and nn<=n);assert passed==event_pass
   out.update({arm+'_yield':yy,arm+'_I':ii,arm+'_N':nn,arm+'_yield_vs_expert_pct':100*(yy/y-1),arm+'_water_saving_vs_expert_pct':100*(1-ii/i),arm+'_N_saving_vs_expert_pct':100*(1-nn/n),arm+'_WP_ET_vs_expert_pct':100*(wp/expert['WP_ET']-1),arm+'_PFP_N_vs_expert_pct':100*(pf/expert['PFP_N']-1) if pd.notna(pf) else np.nan,arm+'_expert_pass':passed,arm+'_strict_yield_and_both_savings':bool(yy>y and ii<i and nn<n)})
  out['newly_passed']=not out['original_expert_pass'] and out['assisted_expert_pass'];out['lost_pass']=out['original_expert_pass'] and not out['assisted_expert_pass'];rows.append(out)
d=pd.DataFrame(rows);pd.DataFrame(experts).to_csv(O/'2023_Expert基线.csv',index=False,encoding='utf-8-sig');d.to_csv(O/'2023相对Expert完整指标.csv',index=False,encoding='utf-8-sig');passed=d[d.assisted_expert_pass].copy();passed.to_csv(O/'2023相对Expert达标清单.csv',index=False,encoding='utf-8-sig')
sites=[]
for site,g in d.groupby('site',sort=False):
 sites.append(dict(site=site,original_pass_models=', '.join(g.loc[g.original_expert_pass,'method']) or '无',assisted_pass_models=', '.join(g.loc[g.assisted_expert_pass,'method']) or '无',original_pass_count=int(g.original_expert_pass.sum()),assisted_pass_count=int(g.assisted_expert_pass.sum())))
s=pd.DataFrame(sites);s.to_csv(O/'2023_Expert达标变化.csv',index=False,encoding='utf-8-sig')
note='门槛沿用此前筛选标准：产量≥同站同年Expert，灌溉≤Expert、施氮≤Expert，不使用减产容忍率。Expert数据与20261128代表策略图、此前Top8筛选基线逐站核对一致。资源采用此前Summary总量口径；管理事件总量有0.1—0.2mm舍入差，但已核对不会改变本批任何达标判定。Expert产量保留源文件kg/ha精度，不伪造更多有效数字。'
finding=f'2023年辅助后联合达标{int(d.assisted_expert_pass.sum())}/20，其中{int(d.assisted_strict_yield_and_both_savings.sum())}组产量严格高于Expert且水、氮均严格少于Expert。辅助前达标{int(d.original_expert_pass.sum())}/20；新增YC–PPO、YC–A2C，失去达标SY–PPO、SY–A2C，所以净达标数不变。相对Expert的优势不能全部归因天气辅助；原模型本身已有优势。'
interpret='LC四模型均达标，其中PPO辅助后较Expert增产22.31%、少灌17.09%、少施氮2.04%。HL三个达标模型产量仅高约0.06%，YC两个达标模型仅高约0.20%，宜表述为保产节投，不能夸大为显著增产。FQ四模型都未达到Expert产量，即使最接近的R3也低约0.39%，不能只凭节水就判成功。SY–R3相对自身原模型减产，但仍比Expert高1.57%，水氮分别少15.41%、32.66%；两个参照标准需分开。'
eff='WP_ET仍指产量/实际蒸散，PFP_N指产量/施氮量。Expert两项由其产量、ETCP和N重新计算，避免引用已四舍五入的效率列。减少灌溉不保证WP_ET提高；零N的HL–DQN PFP_N不定义。只限2023一个代表策略/模型/站点，不作多种子或跨年泛化结论。'
show=passed[['site','method','assisted_yield_vs_expert_pct','assisted_water_saving_vs_expert_pct','assisted_N_saving_vs_expert_pct']].rename(columns={'site':'站点','method':'模型','assisted_yield_vs_expert_pct':'相对Expert产量增加_pct','assisted_water_saving_vs_expert_pct':'灌溉减少_pct','assisted_N_saving_vs_expert_pct':'施氮减少_pct'})
page='<!doctype html><meta charset="utf-8"><title>2023相对Expert：产量及水氮投入</title><style>body{font:16px Arial;line-height:1.7;max-width:1450px;margin:25px auto;padding:0 20px}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccc;padding:6px}.scroll{overflow-x:auto}</style><h1>2023年：相对Expert的产量与水氮投入</h1>'+''.join('<p>'+html.escape(x)+'</p>' for x in [finding,note,interpret,eff])+'<p><a href="2023相对Expert完整指标.csv">20组完整CSV（含水氮效率）</a> · <a href="2023相对Expert达标清单.csv">达标清单CSV</a> · <a href="2023_Expert基线.csv">Expert基线</a></p><h2>辅助后达标的全部组合</h2>'+show.round(3).to_html(index=False)+'<h2>前后达标变化</h2>'+s.to_html(index=False)+'<h2>五站Expert基线</h2><div class="scroll">'+pd.DataFrame(experts).round(4).to_html(index=False)+'</div><h2>20组全部结果</h2><div class="scroll">'+d.round(4).to_html(index=False,na_rep='不定义')+'</div>'
(O/'expert_comparison_2023.html').write_text(page,encoding='utf-8')
audit=dict(status='PASS',expert_sites=5,pairs=20,baseline_matches_prior_top8_and_case_figures=True,original_pass=int(d.original_expert_pass.sum()),assisted_pass=int(d.assisted_expert_pass.sum()),strict_yield_and_both_savings=int(d.assisted_strict_yield_and_both_savings.sum()),newly_passed=d.loc[d.newly_passed,['site','method']].to_dict('records'),lost_pass=d.loc[d.lost_pass,['site','method']].to_dict('records'),event_vs_summary_rounding_does_not_change_pass=True,new_replays=0,sources=sources)
(O/'expert_comparison_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8');print(show.round(3).to_json(orient='records',force_ascii=True));print(json.dumps({k:v for k,v in audit.items() if k!='sources'},ensure_ascii=True))
