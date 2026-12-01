from pathlib import Path
import json,html,time
import pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'results/original_7_14_all_sites_models_10years_20261130'
rows=[json.loads(p.read_text(encoding='utf-8')) for p in (O/'cases').glob('*/*/*/complete.json')]
def generate():
 if not rows:
  (O/'index.html').write_text('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="60"><h1>原版7/14天规则：五站四模型十年</h1><p>技术验证中，正式配对结果0/200。原模型和辅助组使用相同seed/checkpoint与天气。</p><a href="smoke.log">接口检查日志</a>',encoding='utf-8');return
 d=pd.DataFrame(rows).sort_values(['site','method','year']);d.to_csv(O/'paired_results.csv',index=False)
 d['strict_improvement']=d.joint_pass & ((d.yield_delta>1e-7)|(d.water_delta<0)|(d.nitrogen_delta<0));d['yield_lower']=d.yield_delta < -1e-7
 groups=[]
 for (site,method),g in d.groupby(['site','method']):
  groups.append(dict(site=site,method=method,completed_years=len(g),target_years=10,original_yield_mean=g.original_yield_kg_ha.mean(),assisted_yield_mean=g.assisted_yield_kg_ha.mean(),yield_delta_mean=g.yield_delta.mean(),assisted_yield_sd=g.assisted_yield_kg_ha.std(),worst_yield_delta=g.yield_delta.min(),water_delta_mean=g.water_delta.mean(),N_delta_mean=g.nitrogen_delta.mean(),joint_pass_years=int(g.joint_pass.sum()),strict_gain_years=int(g.strict_improvement.sum()),yield_lower_years=int(g.yield_lower.sum())))
 summary=pd.DataFrame(groups);summary.to_csv(O/'site_model_summary.csv',index=False)
 progress=json.loads((O/'progress.json').read_text()) if (O/'progress.json').exists() else {};queue=json.loads((O/'queue_status.json').read_text()) if (O/'queue_status.json').exists() else {}
 intro=f'已完成{len(d)}/200个站点×模型×年份配对。每组合一个冻结代表seed/checkpoint。原版规则包含土壤状态、每日7天决策与每14天重规划；未加入120mm预算、历史情景稳健筛选或强制扣减后续灌溉。'
 limits='结果未齐时各模型覆盖年份不同，暂不能用当前均值作公平排名。严格联合达标为实际产量不降、水量和氮量均不增；全部年均值改善不代表逐年达标。本批无同优化器无预报组，不能把收益全部归因天气信息。PFP_N在N=0时缺失。FQ2018使用项目已有纠正天气，两组一致；旧数据不覆盖。'
 page='<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="60"><title>原版7/14天五站四模型十年</title><style>body{font:16px Arial;line-height:1.6;max-width:1450px;margin:25px auto;padding:0 20px}table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ccc;padding:5px}.scroll{overflow-x:auto}</style><h1>原版7/14天规则：五站四模型十年</h1><p>'+html.escape(intro)+'</p><p>'+html.escape(limits)+'</p><h2>最近日进度</h2><pre>'+html.escape(json.dumps(progress,ensure_ascii=False,indent=2))+'</pre><h2>逐站逐模型汇总</h2><div class="scroll">'+summary.round(3).to_html(index=False)+'</div><h2>逐年配对</h2><div class="scroll">'+d[['site','method','year','seed','step','original_yield_kg_ha','assisted_yield_kg_ha','yield_change_pct','original_irrigation','assisted_irrigation','original_nitrogen','assisted_nitrogen','joint_pass','reused']].round(3).to_html(index=False)+'</div><h2>数据与日志</h2><ul>'+''.join(f'<li><a href="{x}">{x}</a></li>' for x in ['frozen_models.csv','paired_results.csv','site_model_summary.csv','smoke.log','smoke_pass.json','queue_status.json','progress.json','protocol_identity.json'])+'</ul>'
 priority_count=int(d.year.eq(2023).sum())
 blocked=[json.loads(p.read_text()) for p in (O/'cases').glob('*/*/2023/blocked.json') if not (p.parent/'complete.json').exists()]
 if blocked:page=page.replace('<h2>最近日进度</h2>','<h2>技术问题尚未完成的组合</h2><p>这些组合没有效果结论，不填零、不计作失败策略。其他2023组合继续计算；未解决前不启动其余年份。</p>'+pd.DataFrame(blocked)[['site','method','year','status','log']].to_html(index=False)+'<h2>最近日进度</h2>')
 page=page.replace('<h2>最近日进度</h2>',f'<h2>2023年优先汇报</h2><p>已完成{priority_count}/20组；<a href="daily_comparisons_2023/index.html">2023年逐日对照图与PNG/PDF/SVG下载</a>。完成2023后继续其余年份。</p><h2>最近日进度</h2>')
 (O/'index.html').write_text(page,encoding='utf-8')
 (O/'readout.md').write_text('# 原版规则十年验证\n\n'+intro+'\n\n'+limits+'\n\n完成后才作整体结论。详见index.html及CSV。\n',encoding='utf-8')
 if len(d)==200:
  assert len(d.drop_duplicates(['site','method','year']))==200 and d.status.eq('PASS').all()
  audit=dict(status='PASS',complete_pairs=200,sites=5,models=4,years=10,joint_pass_pairs=int(d.joint_pass.sum()),strict_gain_pairs=int(d.strict_improvement.sum()),no_new_training=True)
  (O/'final_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
generate()
