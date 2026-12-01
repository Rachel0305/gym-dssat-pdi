from pathlib import Path
import json,csv,statistics,hashlib
root=Path.cwd();batch=root/'results/sy_forecast_seeds1_7_095_20261022';out=root/'results/sy_forecast_eight_seed_audit_097_20261023';out.mkdir(exist_ok=False)
rows=list(csv.DictReader((batch/'main100k_seed_year_rows.csv').open(encoding='utf-8-sig')));assert len(rows)==80
checks=[]
for seed in range(8):
 folder=root/'results/sy_forecast_seed0_100k_091_20261022' if seed==0 else batch/f'seed{seed}'
 assert json.loads((folder/'protected_files_check.json').read_text())['unchanged']
 for year in range(2014,2024):
  trace=[json.loads(s) for s in (folder/f'eval_100000_{year}_steps.jsonl').read_text().splitlines()]
  summary=json.loads((folder/f'eval_100000_{year}_summary.json').read_text())
  r=next(r for r in rows if int(r['seed'])==seed and int(r['year'])==year)
  assert all(t['mask'][t['action']] for t in trace)
  assert trace[-1]['terminated'] and not trace[-1]['truncated']
  for field,source in [('I','forecast_I'),('N','forecast_N')]:
   assert abs(sum(t[field] for t in trace)-float(r[source]))<1e-6
   assert abs(summary[field]-float(r[source]))<1e-6
  assert abs(summary['yield_kg_ha']-float(r['forecast_yield']))<1e-6
  if summary['N']:assert abs(summary['PFP_N']-summary['yield_kg_ha']/summary['N'])<1e-8
  checks.append(dict(seed=seed,year=year,steps=len(trace),passed=True))
means=list(csv.DictReader((batch/'main100k_seed_means.csv').open(encoding='utf-8-sig')))
lines=['# SY天气输入八种子主终点核验','', '核验80条seed-year结果：原文件保护、动作合法、正常结束、逐步水氮求和、评估汇总与主表一致，PFP_N计算一致。产量使用已有DSSAT衍生汇总，未独立重读Summary.OUT；未新增模拟或训练。', '', '|seed|产量kg/ha|灌溉mm|施氮kg/ha|同编号基线产量差kg/ha|', '|---|---:|---:|---:|---:|']
for r in means:lines.append(f"|{r['seed']}|{float(r['forecast_yield']):.2f}|{float(r['forecast_I']):.2f}|{float(r['forecast_N']):.2f}|{float(r['delta_yield']):+.2f}|")
lines+=['', '八seed平均：产量9685.43对9719.38kg/ha（-0.35%）；灌溉141.56对172.88mm（-18.11%）；氮202.50对204.50kg/ha（-0.98%）；平均年度PFP_N 50.55对50.85（-0.57%）。seed级产量SD 502.61对548.08kg/ha，此处只是描述性离散程度，不证明可靠性改善。', '', '节水不是均匀发生：预报版seed3与seed6平均都只灌45mm，产量分别8838.50和9071.04kg/ha；seed2与seed5则接近灌溉上限，平均240和238.5mm。应将低投入低产与维持产量的节水区分，不能仅用总体均值宣称稳定优势。', '', '按相同编号列差异仅便于追踪，新增12维输入改变初始化随机流，不能将该编号视为严格配对随机试验。统计独立单位应为8个训练seed，不是80条seed-year记录。2014—2023是重复使用历史验证年。', '', '现有seed0三年九次置换未改变确定性动作，其他seed尚未做同类响应诊断；不能把整体表现差异直接归功于实际利用预报。', '', '结论：该输入训练方案在SY呈现平均灌溉减少而平均产量接近基线的结果，但seed间管理行为分化明显，尚不支持稳定增产或信息因果收益。优化指标日志未接入是记录缺口；不为补日志自动重训。其他站点尚未启动。']
(out/'report_zh.md').write_text('\n'.join(lines),encoding='utf-8')
(out/'verification.json').write_text(json.dumps(dict(status='passed_existing_record_consistency',seed_year_checks=checks,new_simulations=0,new_training=0,limitations=['No independent raw Summary.OUT yield reparse','No statistical reliability claim','No causal forecast value inference']),indent=2))
print('80/80 existing-record checks passed; report saved')
