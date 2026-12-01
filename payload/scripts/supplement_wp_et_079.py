from pathlib import Path
import csv,json,hashlib,statistics as st,random
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/wp_et_079_20261031_attempt02';OUT.mkdir(exist_ok=False);hashes={}
def read(rel):
 p=ROOT/rel;hashes[str(rel)]=hashlib.sha256(p.read_bytes()).hexdigest()
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(name,rows):
 with (OUT/name).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
a=read('results/three_route_results_126_20261027/annual_1200.csv');p=read('results/three_route_results_126_20261027/policy_120.csv')
f=read('results/forecast_five_scenario_120_corrected_HL_20261027/all_five_sites_seed_year_scenario.csv');audit=[]
for site in ['SY','HL','LC','YC','FQ']:
 for route in ['historical','augmented','forecast']:
  for seed in range(8):
   if route!='forecast':
    rel=f'2V02/deliverables/{site}/{route}/seed_{seed:02d}/tables/yearly_metrics.csv';src=read(rel);src=[x for x in src if x['scenario']==f'ppo_seed_{seed}']
   else:
    rel='results/forecast_five_scenario_120_corrected_HL_20261027/all_five_sites_seed_year_scenario.csv';src=[x for x in f if x['site']==site and int(x['seed'])==seed and x['scenario']=='rl_candidate']
   assert len(src)==10
   for x in src:
    year=int(x['year']);yy=float(x['grain_yield_kg_ha']);et=float(x['etcp_mm']);source=rel
    if route=='forecast' and site=='FQ' and year==2018:
     folder=f'results/fq2018_forecast_reassessment_125_20261027/seed{seed}';sp=ROOT/folder/'eval_100000_2018_summary.json';hashes[str(sp.relative_to(ROOT))]=hashlib.sha256(sp.read_bytes()).hexdigest();yy=float(json.loads(sp.read_text())['yield_kg_ha'])
     op=ROOT/folder/'eval_100000_2018_snapshot/dssat/Summary.OUT';hashes[str(op.relative_to(ROOT))]=hashlib.sha256(op.read_bytes()).hexdigest();ls=op.read_text(errors='replace').splitlines();h=next(z for z in ls if z.startswith('@'));last=next(z for z in reversed(ls) if z.strip() and z.lstrip()[0].isdigit());end=h.index('ETCP')+4;et=float(last[end-5:end]);source=str(op.relative_to(ROOT))
    assert et>0
    r=next(z for z in a if z['site']==site and z['regime']==route and int(z['seed'])==seed and int(z['year'])==year)
    assert abs(float(r['grain_yield_kg_ha'])-yy)<1e-6
    value=float(r['WP_ET_kg_m3']);error=value-yy/et/10
    rounding_bound=.005+abs(yy/(et-.05)/10-yy/et/10)+1e-8
    assert abs(error)<=rounding_bound,(site,route,seed,year,error,rounding_bound)
    audit.append(dict(site=site,regime=route,seed=seed,year=year,yield_kg_ha=yy,etcp_mm=et,reported_wp_et=value,recomputed_wp_et=yy/et/10,error=error,rounding_bound=rounding_bound,source=source))
assert len(audit)==1200
rng=random.Random(20261031)
def interval(x,y,n=4000):
 b=sorted(st.mean(rng.choices(x,k=len(x)))-st.mean(rng.choices(y,k=len(y))) for _ in range(n));return b[int(n*.025)],b[int(n*.975)-1]
groups=[];effects=[];annual=[]
for site in ['SY','HL','LC','YC','FQ']:
 vals={}
 for route in ['historical','augmented','forecast']:
  q=[r for r in p if r['site']==site and r['regime']==route];assert len(q)==8
  for r in q:
   aa=[float(x['WP_ET_kg_m3']) for x in a if x['site']==site and x['regime']==route and x['seed']==r['seed']];assert len(aa)==10 and abs(st.mean(aa)-float(r['WP_ET_kg_m3']))<1e-8
  v=[float(r['WP_ET_kg_m3']) for r in q];vals[route]=v;groups.append(dict(site=site,regime=route,n=8,mean=st.mean(v),sd=st.stdev(v),minimum=min(v),maximum=max(v)))
 for target,base in [('augmented','historical'),('forecast','historical'),('forecast','augmented')]:
  x,y=vals[target],vals[base];lo,hi=interval(x,y);effects.append(dict(site=site,contrast=target+' minus '+base,difference=st.mean(x)-st.mean(y),low=lo,high=hi,interpretation='route_difference_only' if base=='augmented' else 'primary_descriptive_contrast'))
 for year in range(2014,2024):
  v={route:[float(r['WP_ET_kg_m3']) for r in a if r['site']==site and r['regime']==route and int(r['year'])==year] for route in ['historical','augmented']};lo,hi=interval(v['augmented'],v['historical']);annual.append(dict(site=site,year=year,difference=st.mean(v['augmented'])-st.mean(v['historical']),low=lo,high=hi))
save('source_formula_audit_1200.csv',audit);save('group_wp_et_15.csv',groups);save('wp_et_contrasts_15.csv',effects);save('annual_augmented_minus_historical_50.csv',annual)
lines=['# WP_ET补充分析','','1200条年度值完成源表ETCP公式核对，误差均在WP两位小数与ETCP一位小数的联合舍入界内；历史/增强来源为已有交付表ETCP，未逐个重新读取800份原始Summary.OUT。预报FQ2018直接读取125修订Summary.OUT。未新增模拟。首次尝试使用仅WP舍入界0.0051，在SY预报seed1/2017失败（误差0.0051923）；本次加入ETCP±0.05mm传播误差，逐行保存界限。','单位：Y(kg/ha)/ETCP(mm)/10=kg/m³。统计口径为每seed十年年度比值均值，不是十年总产量除以总ET。','', '|站点|增强−历史|95%区间|预报−历史|95%区间|','|---|---:|---|---:|---|']
for site in ['SY','HL','LC','YC','FQ']:
 e=[r for r in effects if r['site']==site];u,v=e[:2];lines.append(f"|{site}|{u['difference']:.3f}|[{u['low']:.3f}, {u['high']:.3f}]|{v['difference']:.3f}|[{v['low']:.3f}, {v['high']:.3f}]|")
lines+=['','区间为固定2014—2023评价年份下独立seed bootstrap4000次，未作多重比较校正，不支持无效或等效判断。','重要修正：126组装脚本明确没有增强+预报第四组，因此076中的forecast minus augmented不能解释为增强基础上预报增量；只保留为路线比较。3.3主要比较应为预报与历史训练策略，具体因果归因仍取决于合同可比性。','3.1/3.2指标统一补充WP_ET，同时保留产量、灌溉、施氮、PFP_N。WP_ET提高不等于灌溉节约，不能替代资源投入指标；无需为本轮补充指标追加实验。','输入表存在unified_reward字段，但其与训练episode奖励是否同定义尚未核实，不直接作为统一综合奖励。本轮仅处理WP_ET。']
(OUT/'report_zh.md').write_text('\n'.join(lines),encoding='utf-8')
for rel in ['scripts/supplement_wp_et_079.py','prompt_02/079_wp_et_supplement_20261031.md','scripts/assemble_three_route_results_126.py']:hashes[rel]=hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()
(OUT/'source_sha256.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8');(OUT/'verification.json').write_text(json.dumps(dict(annual_source_formula_checks=1200,policy_aggregation_checks=120,max_absolute_formula_error=max(abs(x['error']) for x in audit),new_training=0,new_simulations=0),indent=2),encoding='utf-8')
print(json.dumps({'output':str(OUT),'annual_checks':len(audit),'status':'completed'},ensure_ascii=True))
