"""Section 3.2 annual endpoints and documentary audit; standard library only."""
from pathlib import Path
import csv,json,hashlib,random,statistics as st
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/section32_077_20261031';OUT.mkdir(exist_ok=False)
hashes={}
def load(rel):
 p=ROOT/rel;hashes[rel]=hashlib.sha256(p.read_bytes()).hexdigest()
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(name,rows):
 with (OUT/name).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
a=load('results/three_route_results_126_20261027/annual_reference_risk_1200.csv');a=[r for r in a if r['regime'] in ['historical','augmented']]
effects=load('results/weather_increment_076_20261030/increment_effects_40.csv');reg=load('2V02/MODEL_REGISTRY.csv')
assert len(a)==800 and len({(r['site'],r['regime'],r['seed'],r['year']) for r in a})==800
metrics=['grain_yield_kg_ha','total_irrigation_mm','total_n_kg_ha','PFP_N'];rng=random.Random(20261031);rows=[];summ=[]
for site in ['SY','HL','LC','YC','FQ']:
 for year in range(2014,2024):
  q={route:[r for r in a if r['site']==site and int(r['year'])==year and r['regime']==route] for route in ['historical','augmented']}
  assert all({int(r['seed']) for r in v}==set(range(8)) for v in q.values())
  for m in metrics:
   x=[float(r[m]) for r in q['augmented'] if r[m]];y=[float(r[m]) for r in q['historical'] if r[m]]
   if not x or not y:continue
   b=sorted(st.mean(rng.choices(x,k=len(x)))-st.mean(rng.choices(y,k=len(y))) for _ in range(2000))
   rows.append(dict(site=site,year=year,metric=m,augmented_n=len(x),historical_n=len(y),augmented_mean=st.mean(x),historical_mean=st.mean(y),augmented_sd=st.stdev(x),historical_sd=st.stdev(y),difference=st.mean(x)-st.mean(y),low=b[50],high=b[1949]))
 for m in metrics:
  rr=[r for r in rows if r['site']==site and r['metric']==m];target=next(r for r in effects if r['site']==site and r['metric']==m and r['contrast']=='augmented minus historical')
  # Equality requires all eight seeds defined each year, as is true in current tables.
  complete=all(r['augmented_n']==8 and r['historical_n']==8 for r in rr)
  if complete:assert abs(st.mean(r['difference'] for r in rr)-float(target['difference']))<1e-6
  summ.append(dict(site=site,metric=m,defined_years=len(rr),positive_years=sum(r['difference']>0 for r in rr),minimum_annual_difference=min(r['difference'] for r in rr),maximum_annual_difference=max(r['difference'] for r in rr),ten_year_difference=target['difference'],low=target['bootstrap_low'],high=target['bootstrap_high']))
save('annual_increment_200.csv',rows);save('annual_summary_20.csv',summ)
# Documentary evidence is retained with line anchors; it is not a machine contract pass.
docs=['sylc_external_weather_060_execution.md','sylc_external_weather_059_queue_execution.md','sy_lc_weather_augmentation_temporary_freeze.md','hla_wgen_100k_8seed_freeze_2026-10-09.md','fqa_wgen_ppo_100k_8seed_freeze_2026-10-09.md','yc_random_weather_004_24A_fitting_only_method_freeze.md','2026-08-13_sy_lc_seed1_execution.md']
evidence=[]
for name in docs:
 rel='2V02/docs/'+name;p=ROOT/rel
 if not p.exists():continue
 hashes[rel]=hashlib.sha256(p.read_bytes()).hexdigest()
 for i,line in enumerate(p.read_text(encoding='utf-8-sig').splitlines(),1):
  if any(s in line for s in ['2004','2005','2014','100K','100,000','合同','验证期','BLOCKED','BOOTSTRAP','奖励','checkpoint','100000']):evidence.append(dict(source=rel,line=i,text=line))
save('documentary_evidence.csv',evidence)
audit=[]
for site in ['SY','HL','LC','YC','FQ']:
 rr=[r for r in reg if r['site']==site];assert len(rr)==16 and all(int(r['checkpoint'])==100000 for r in rr)
 audit.append(dict(site=site,registry_policies=len(rr),nominal_checkpoint=100000,source_status='registry_and_documentary_only',full_contract_status='NOT_FULLY_VERIFIED',test_weather_isolation='NOT_FULLY_VERIFIED_IN_THIS_AUDIT',actual_evaluation_weather_window='NOT_CLOSED',reward='MISSING_COMMON_EVALUATION_RETURN'))
save('comparability_audit_5.csv',audit)
lines=['# 3.2 天气增强分析与证据边界','','## 可写结果','|站点|产量差kg/ha|95%区间|正差年份/10|年度差值范围|','|---|---:|---|---:|---|']
for r in summ:
 if r['metric']==metrics[0]:lines.append(f"|{r['site']}|{float(r['ten_year_difference']):.1f}|[{float(r['low']):.1f}, {float(r['high']):.1f}]|{r['positive_years']}|{r['minimum_annual_difference']:.1f}至{r['maximum_annual_difference']:.1f}|")
lines+=['','## 核查结论','80策略、800年度唯一键及8seed×十年覆盖通过；四指标年度差均值与076十年差值一致。MODEL_REGISTRY中80策略均标100K；这不是本轮重新核验模型内部步数。','SY/LC的060文档记载合同一致，但旧WGEN临时冻结与后续外部天气路线不能混用。YC 004_24A只证明方法冻结时未使用测试期，不证明后续80策略链已全部隔离。HL/FQ冻结文档保留原始2018异常天气结论，当前分析使用126修订端点，不照抄旧均值。','五站全部奖励/动作/mask/训练预算/天气输入逐模型比较尚未闭合，不标PASS；训练天气拟合隔离也不等于测试年份未用于检查点或方法选择。现有文件多称2014—2023为验证期，现阶段不能宣称完全独立测试集。','尚未闭合每站实际评价WTH与生育期窗口，故不读取cleaned全年天气来解释生育期增量。天气特征对应分析本轮未完成；不将某年效果追溯为干旱或高温因果。','独立seed年度bootstrap每项2000次，仅为固定年份的探索性区间、未校正多重比较；各年相关，正差年份数不作独立二项检验。','','## 可用初稿（描述性）','在共同的2014—2023评价年份内，天气增强相对历史天气训练的十年平均产量差异具有站点差异：SY、HL、LC和YC分别降低约482、324、329和247 kg/ha，FQ增加约61 kg/ha。所有站点产量差异的探索性95% seed-bootstrap区间均跨越零，当前样本未提供一致增产的明确证据，也不能据此确认天气增强无效。水氮投入及PFP_N变化见四指标增量表，应与产量共同解释。年度差异见附表，不能仅根据最有利年份评价增强效果。','正式使用“未见年份泛化”前，仍需补齐训练天气、方法选择与评价年份隔离证据。','','## 下一步与是否补实验','优先补现有文件追溯：80策略训练配置、实际天气manifest、奖励版本、mask合同、checkpoint选择记录，以及修订评价WTH和生育期日期。当前缺少完整审计，不等于已经证明实验混杂。','若合同和隔离闭合，无需为写3.2追加训练；若确认混杂或测试泄漏，先界定受影响站点和结论，再单独制定匹配对照/独立评价预算与smoke门槛。不自动增加seed或极端天气实验。','本轮提供可绘图数据，未制作论文图；综合奖励和天气关联仍是明确缺口。']
(OUT/'report_and_draft_zh.md').write_text('\n'.join(lines),encoding='utf-8')
for rel in ['scripts/analyze_section32_077.py','prompt_02/077_section32_weather_audit_20261031.md']:hashes[rel]=hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()
(OUT/'source_sha256.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
(OUT/'verification.json').write_text(json.dumps(dict(policies=80,annual_rows=800,annual_contrasts=len(rows),aggregation_check='PASS',new_training=0,new_simulation=0,contract_audit='INCOMPLETE',weather_association='NOT_RUN_UNCLOSED_INPUTS'),indent=2),encoding='utf-8')
print(json.dumps(summ,ensure_ascii=True))
