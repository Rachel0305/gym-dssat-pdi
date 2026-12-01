from pathlib import Path
import json,hashlib,html
import pandas as pd
from PIL import Image
R=Path(__file__).resolve().parents[1];D=R/'results/all_models_best_checkpoint_three_sets_20261129';B=D/'revision_fq2018_layout_stability'
trade=pd.read_csv(B/'low_sd_tradeoffs.csv');assert len(trade)==20 and trade.n.eq(8).all()
assert (trade.mean_change_pct>=-5.00001).all() and (trade.alternative_SD<=trade.baseline_SD+1e-6).all()
assert (trade.alternative_qualified>=trade.baseline_qualified).all()
for mode in ['baseline','low_sd']:
 p=B/mode;a=pd.read_csv(p/'all_candidate_annual_metrics.csv');sel=pd.read_csv(p/'selected_top8.csv',keep_default_na=False)
 assert len(a)==10120 and not a.duplicated(['policy_id','year']).any()
 assert a.groupby('policy_id').year.nunique().eq(10).all()
 assert a[(a.site=='FQ')&(a.year==2018)].policy_id.nunique()==196
 assert len(sel)==160 and not sel.duplicated(['method','site','regime','seed']).any()
 annual=pd.read_csv(p/'annual_site_panels/annual_case_policy_metrics.csv');assert len(annual)==250 and not annual.duplicated(['site','method','year']).any()
 assert len(annual[(annual.site=='FQ')&(annual.year==2018)])==5
 for folder,n in [('annual_site_panels',5),('case_year_panels_2023',5),('seed_sensitivity',9)]:
  assert len(list((p/folder).glob('*.png')))==n and len(list((p/folder).glob('*.pdf')))==n
  for img in (p/folder).glob('*.png'):
   with Image.open(img) as im:im.verify()
q=pd.read_csv(D/'four_stage_candidates.csv')
for r in q[q.site=='FQ'].itertuples():
 p=D/'replays'/r.policy_id/'seasons.csv'
 if p.exists():
  old=pd.read_csv(p);assert set(old.year)==set(range(2014,2024))-{2018}
 assert all((D/'replays'/r.policy_id/str(y)/'season.json').exists() for y in range(2014,2024) if y!=2018)
cm=json.loads((R/'benchmark_results/088_00_fq2018_input_quality_correction/088_00_correction_manifest.json').read_text())
for key,sha in [('source_weather','source_weather_sha256'),('corrected_weather','corrected_weather_sha256')]:assert hashlib.sha256((R/cm[key]).read_bytes()).hexdigest()==cm[sha]
audit=dict(status='PASS',FQ2018_corrected_policies=196,candidate_years=10,baseline_png=19,baseline_pdf=19,alternative_png=19,alternative_pdf=19,original_weather_unchanged=True,source_season_tables_preserved_after_documented_recovery=True,mean_loss_limit_pct=5,qualified_count_not_reduced=True,alternative_is_posthoc_subset_not_training_stability=True,search_is_finite_center_milp_not_global_certificate=True)
(B/'revision_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
dqn=trade[trade.method=='DQN'][['site','baseline_mean','alternative_mean','mean_change_pct','baseline_SD','alternative_SD','SD_reduction_pct']]
text='# 修订完成\n\nFQ四阶段全部196个候选已用既有修正天气补齐2018。FQ排名与均值统一改为十年，Expert 2018沿用已保存修正天气模板。原九年版本保留。2018气候面板也重算为修正天气的年雨量与年均温。\n\n七情景图已改为10天一刻度、图内左上角编号名称、缩短高度和面板间距、恢复两条右轴线。\n\nbaseline/是数据和样式修订后的主版；low_sd/是每组仍8个、均产损失不超过5%、Expert达标数不减少的低离散备选，同样提供三套图。每版19 PNG+19 PDF。\n\nDQN权衡：\n\n'+dqn.to_string(index=False)+'\n\n其他模型在部分站点产量SD下降较明显，但DQN在当前搜索中的降幅仅0—8.6%，不足以解决其总体分散问题；尤其SY未找到满足约束的改善。对DQN我更建议保留基准为主结果，低SD队列仅作备选，不以轻微SD下降换取更低均产。\n\n本轮低离散筛选使用同一评估数据，是事后选择，不能声称算法训练稳定性提高；应保留原候选/种子分布及明确选择条件，避免将较整齐的散点当作未筛选训练的证据。MILP有限中心搜索不宣称全局最优。\n\n故障记录：初次补算包装器缺少执行命名空间变量，已修复；独立年份回放首次覆盖了6个源汇总CSV，原逐年结果始终保留，已备份并由原9年JSON恢复，审计核验全部196个源汇总仍为原9年。低SD初次渲染因空训练域被groupby丢弃而失败，已显式补空值，失败产物保留在low_sd_failed_groupby/。日期混合格式已显式解析。细节见worker_fix_record.json及backups/fq2018_revision_20261129。\n'
(B/'交付说明.md').write_text(text,encoding='utf-8')
page='<!doctype html><meta charset="utf-8"><title>FQ2018与图形修订及低离散备选</title><style>body{font-family:Arial,sans-serif;max-width:1250px;margin:30px auto;padding:0 20px}img{width:100%;height:auto}table{border-collapse:collapse}td,th{padding:6px;border:1px solid #ccc}nav a{margin-right:20px}</style><h1>FQ2018补齐、版式修订与低离散备选</h1><p>两版均保持8个策略。低离散版约束均产损失≤5%、Expert达标数量不减少；它是事后筛选的展示队列，不代表训练稳定性改善。</p><nav><a href="#baseline">修订主版</a><a href="#low_sd">低离散备选</a><a href="low_sd_tradeoffs.csv">全部权衡表CSV</a><a href="交付说明.md">说明</a></nav><h2>DQN权衡</h2>'+dqn.round(3).to_html(index=False)
for mode,label in [('baseline','修订主版'),('low_sd','低离散备选')]:
 page+=f'<h2 id="{mode}">{label}</h2><p><a href="{mode}/selected_top8.csv">Top8清单</a> · <a href="{mode}/representative_policies.csv">代表策略</a></p>'
 for folder,title in [('annual_site_panels','十年逐指标图'),('case_year_panels_2023','2023七情景图'),('seed_sensitivity','九张种子散点均值图')]:
  page+=f'<h3>{title}</h3>'
  for p in sorted((B/mode/folder).glob('*.png')):
   rel=p.relative_to(B).as_posix();page+=f'<p>{html.escape(p.stem)} <a href="{rel}">PNG</a> · <a href="{p.with_suffix(".pdf").relative_to(B).as_posix()}">PDF</a></p><img loading="lazy" src="{rel}">'
(B/'index.html').write_text(page,encoding='utf-8');print(json.dumps(audit,ensure_ascii=False));print(dqn.to_string(index=False))
