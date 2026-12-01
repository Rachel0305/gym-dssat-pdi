from pathlib import Path
from datetime import date
import json,hashlib,html
import pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'results/robust_preserve_2015_20261129'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
status=read(O/'status.json');assert status['status']=='complete'
f=pd.read_csv(O/'factorial_2015.csv');d=pd.read_csv(O/'robust_case_results.csv');pred=pd.read_csv(O/'scenario_predictions.csv');effects=read(O/'factorial_effects.json');scenes=read(O/'frozen_scenarios.json')
assert len(f)==4 and f.irrigation.eq(105).all() and len(d)==4 and scenes['selected']==[2004,2009,2013]
baseline=float(f[(f.june_advance==0)&(f.august_advance==0)].iloc[0].yield_kg_ha);f['change_vs_original_pct']=100*(f.yield_kg_ha/baseline-1)
phys=[];root=O/'factorial/branches';orig=read(root/'j0_a0/decisions.json');advanced=read(root/'j1_a0/decisions.json');a={x['date']:x for x in orig};b={x['date']:x for x in advanced}
for ds in sorted(set(a)&set(b)):
 row=dict(date=ds,original_mm=a[ds]['applied']//4*15,june_advance_mm=b[ds]['applied']//4*15)
 for k in ['AW','TAW','root','biomass','grain','stress','EP']:
  row['original_'+k]=a[ds]['after'][k];row['advance_'+k]=b[ds]['after'][k];row[k+'_delta']=b[ds]['after'][k]-a[ds]['after'][k]
 phys.append(row)
pd.DataFrame(phys).to_csv(O/'june_advance_daily_effects.csv',index=False)
phys_summary=dict(original_stress_sum=sum(x['after']['stress'] for x in orig),advance_stress_sum=sum(x['after']['stress'] for x in advanced),stress_definition='native swfac as existing experiment; sum is a diagnostic index, not days',first_biomass_improvement=next((r['date'] for r in phys if r['biomass_delta']>1e-6),None),first_grain_improvement=next((r['date'] for r in phys if r['grain_delta']>1e-6),None))
(O/'physiological_trace_summary.json').write_text(json.dumps(phys_summary,indent=2),encoding='utf-8')
count=0;budgetcount=0
for p in O.rglob('result.json'):
 v=read(p);assert v['status']=='ok';count+=1
 if 'budget_mm' in v:
  records=read(R/v['records_path']);spent=0
  for rec in records:
   spent+=rec['applied']//4*15;assert spent==rec['spent_mm'] and spent<=120
  assert spent==v['irrigation'];budgetcount+=1
weathercount=0
for p in (O/'cases').glob('*/weather/*/provenance.json'):
 v=read(p);assert hashlib.sha256((R/v['path']).read_bytes()).hexdigest()==v['sha256'];assert v['window_exact'] and v['outside_window_historical'];assert (date.fromisoformat(v['known_through'])-date.fromisoformat(v['today'])).days==v['horizon']-1;weathercount+=1
assert weathercount==18
audit=dict(status='PASS',case_gate=status['case_gate'],new_successful_simulations=count,budget_checked_simulations=budgetcount,forecast_files_checked=weathercount,actual_first_step_checks=True,original_scripts_and_results_modified=False,trained=False,full_season_rolling_started=False,expand=False)
(O/'delivery_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
manifest={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [R/'prompts/20261129_robust_weather_preserve_2015.md',R/'scripts/run_robust_preserve_2015_20261129.py',R/'scripts/report_robust_preserve_2015_20261129.py',R/'scripts/budget_shield_engine_20261129.py',R/'scripts/rolling_native_engine_20261129.py']}
(O/'execution_source_hashes.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
facts=[
 '完成prompt指定的收益归因与3历史续接情景案例验证。技术核验通过；案例效果门禁失败，未启动2015/2023完整滚动，也未扩大模型/站点。',
 '2015原DQN与原辅助控制器实际动作只差4天，构成两次等量时移：45mm由6月20日提前至6月13日；15mm由8月14日提前至8月8日。四个固定日历组合均保持105mm总灌溉，原日历与双时移分别独立复现4552.52和4849.29 kg/ha。',
 f'只提前6月灌溉，产量4931.71 kg/ha，较原模型增产{100*(4931.7138671875/baseline-1):.2f}%；6月时移在8月不变时贡献379.19 kg/ha。只提前8月则产量4575.19，贡献22.67 kg/ha；但已经提前6月后，再提前8月反而少产82.42，交互项为-105.09 kg/ha。因此不能不看前期状态就把8月时移一概标为有害。',
 f'生理轨迹支持时机效应：单独6月时移后，累计原生胁迫指标由{phys_summary["original_stress_sum"]:.3f}降至{phys_summary["advance_stress_sum"]:.3f}，前后逐日AW、根系、生物量与籽粒变化保存在june_advance_daily_effects.csv。指标累加不是胁迫天数；这些是DSSAT模拟内的证据，不是田间因果验证。',
 '归因使用固定整季施策日历以隔离两次时移，属于事后机制分析；4931.71是可复现的模拟日历结果，不能冒充新在线控制器已经取得8.33%增产，也不能把已知未来原模型动作日历交给在线决策。',
 '天气续接在看案例预测前按历史5—10月降水总量固定：2004偏干51.5mm、2009中位493.5mm、2013偏湿846.6mm。2004非常干；它是历史极端情景，不表示有1/3概率。三年原WTH完整覆盖365/366天，未发现负降水、负辐射或最高温低于最低温；未改原数据。真实7/14天窗口仍被精确保留，窗外只接历史天气。历史排序非目标年未来雨量排序，也不是按效果挑年。',
 '三个预算内案例均选择参考0mm：2023-05-08避免额外灌溉造成的损失；2015-08-08也避免在已有6月时移历史上的损失；但2015-06-13的45mm同样被拒绝，失去了启动有益时移的措施，没有任何新增收益。2023-07-31旧轨迹已用150mm，超过固定120mm预算，单列为不适用，未修改历史，也没有把它计作新规则成功或失败。',
 '2015-06-13的45mm候选在6个窗/情景组合中仅2个通过门槛。2004续接下参考与候选籽粒预测均0，而候选120mm高于参考105mm；7天/2009续接下候选少产135.25kg/ha；14天/2013下少产27.72kg/ha。最坏情景筛选因而回退。该拒绝同时受历史补全、资源门槛与续接策略影响，不能归因于“稳健优化必然无效”。',
 '必须区分两种候选：本轮单日筛选让“今天灌45mm”之后交回预算保护原DQN；收益归因中的候选是“今天灌45mm，并取消6月20日45mm”这一整套计划，两者后续管理不同。后续控制器需要把拟提前/延后的灌溉事件成套建模，并在每日重规划中对尚未执行的计划进行一致核验，而非仅给今天动作增加保守门槛。本轮没有评估这套新在线计划，不能声称它一定成功。',
 '按预先规定停止门槛，保留全部失败与预测结果，不再临时换历史情景、放宽产量标准或重选预算；旧2015年6.52%完整滚动结果保持原样。',
]
note='# 保留2015收益：归因与历史续接稳健性验证\n\n'+'\n\n'.join(facts)+'\n\n## 固定日历析因\n\n```text\n'+f.round(5).to_string(index=False)+'\n```\n\n## 案例验证\n\n```text\n'+d.to_string(index=False)+'\n```\n\n## 计算和审计\n\n```json\n'+json.dumps(audit,ensure_ascii=False,indent=2)+'\n```\n\n仅HL DQN seed3 checkpoint100000，案例用于开发，不作外部泛化结论。无新训练，线程1。所有结果在本目录，原始天气、模型与既有结果只读。\n'
(O/'实验报告.md').write_text(note,encoding='utf-8')
page='<!doctype html><meta charset="utf-8"><title>2015收益归因与稳健筛选</title><style>body{font:16px Arial;line-height:1.7;max-width:1250px;margin:32px auto;padding:0 20px}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccc;padding:6px}.scroll{overflow-x:auto}</style><h1>2015收益来源已定位；单日稳健筛选未通过</h1>'+''.join('<p>'+html.escape(v)+'</p>' for v in facts)+'<h2>固定日历析因</h2><div class="scroll">'+f.round(4).to_html(index=False)+'</div><h2>案例结果</h2><div class="scroll">'+d.round(4).to_html(index=False)+'</div><h2>证据文件</h2><ul>'+''.join(f'<li><a href="{x}">{x}</a></li>' for x in ['实验报告.md','factorial_2015.csv','factorial_effects.json','june_advance_daily_effects.csv','frozen_scenarios.json','scenario_predictions.csv','robust_case_results.csv','status.json','delivery_audit.json','run.log'])+'</ul>'
(O/'index.html').write_text(page,encoding='utf-8');print(audit);print(f.to_string(index=False))
