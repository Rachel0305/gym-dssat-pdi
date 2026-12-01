"""Read-only attribution from archived perturbations; standard library only."""
from pathlib import Path
import csv,json,hashlib,collections,math
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/five_site_attribution_071_20261029_attempt02';HASH={}
def source(p):
 p=Path(p)
 if not p.is_absolute():p=ROOT/p
 assert p.resolve().is_relative_to(ROOT)
 k=str(p.relative_to(ROOT));h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(65536),b''):h.update(b)
 HASH[k]=h.hexdigest();return p
def read(p):return json.loads(source(p).read_text(encoding='utf-8-sig'))
def table(p):
 with source(p).open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def write(name,rows):
 with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def fresh():return dict(n=0,changed=0,tv=0.,max_delta=0.,certified_stable=0)
def main():
 OUT.mkdir(exist_ok=False)
 plan=read('results/forecast_policy_response_127_20261027/frozen_plan.json');opportunities=collections.defaultdict(collections.Counter);models=collections.defaultdict(collections.Counter)
 for m in plan['models']:
  site=m['site'];seed=m['seed']
  for entry in m['years']:
   p=source(entry['trace']);assert HASH[str(p.relative_to(ROOT))]==entry['trace_sha256']
   with p.open(encoding='utf-8-sig') as f:
    for line in f:
     r=json.loads(line);mask=r['mask'];n=sum(mask);assert n>0
     d=dict(states=1,forced=n==1,choice=n>1,can_irrigate=any(ok and a//4>0 for a,ok in enumerate(mask)),can_fertilize=any(ok and a%4>0 for a,ok in enumerate(mask)),full_16=n==16)
     opportunities[site].update(d);models[(site,seed)].update(d)
 stats=collections.defaultdict(fresh);unique={};rows_read=0
 for r in table('results/forecast_policy_response_127_20261027/state_response.csv'):
  rows_read+=1;n=int(r['legal_count']);s=r['site'];seed=int(r['seed']);variant=r['variant'];p=float(r['original_action_probability'])
  assert n>=1 and math.isfinite(p)
  if n==1:continue
  uid=(s,seed,int(r['year']),int(r['step']));values=(n,p,int(r['original_action']))
  if uid in unique:assert unique[uid]==values
  else:unique[uid]=values
  if r['input_changed']!='True':continue
  family='shuffle' if variant.startswith('shuffle') else variant
  legal='2-4' if n<=4 else '5-8' if n<=8 else '9-16'
  confidence='p<0.5' if p<.5 else '0.5<=p<0.9' if p<.9 else '0.9<=p<0.99' if p<.99 else 'p>=0.99'
  for kind,group in [('all','all'),('legal',legal),('confidence',confidence)]:
   g=stats[(s,family,kind,group)];g['n']+=1;g['changed']+=r['action_changed']=='True';g['tv']+=float(r['TV']);delta=float(r['max_probability_delta']);g['max_delta']=max(g['max_delta'],delta);g['certified_stable']+=p>.5 and delta<p-.5
 final=[]
 for (s,family,kind,group),g in sorted(stats.items()):final.append(dict(site=s,variant_family=family,stratum=kind,group=group,changed_input_trials=g['n'],action_changes=g['changed'],action_change_pct=100*g['changed']/g['n'],TV_mean=g['tv']/g['n'],max_probability_delta=g['max_delta'],conservative_margin_certified_stable_pct=100*g['certified_stable']/g['n']))
 write('stratified_forecast_response.csv',final)
 site_rows=[]
 for s,g in sorted(opportunities.items()):
  uu=[v for k,v in unique.items() if k[0]==s];assert len(uu)==g['choice']
  site_rows.append(dict(site=s,**dict(g),forced_pct=100*g['forced']/g['states'],choice_pct=100*g['choice']/g['states'],choice_p_ge_099_pct=100*sum(v[1]>=.99 for v in uu)/len(uu),choice_p_lt_09_pct=100*sum(v[1]<.9 for v in uu)/len(uu)))
 write('decision_opportunities.csv',site_rows)
 write('per_model_opportunities.csv',[dict(site=s,seed=seed,**dict(g)) for (s,seed),g in sorted(models.items())])
 # Sources used for cross-experiment synthesis, not merged into forecast trial denominators.
 for p in ['results/ppt_results_update_064/current_2V02_cohort_comparison.csv','results/ppt_results_update_064/all_80_frozen_reference_screen.csv','results/sy_augmentation_closure_070_20261029/report_zh.md','results/sy_single_event_068_20261029_attempt02/paired_results.csv','results/sy_forecast_closed_loop_069_20261029/paired_results.csv','results/sy_checkpoint_diagnosis_067_20261028/report_zh.md','scripts/attribute_five_site_mechanisms_071.py','prompt_02/071_five_site_technical_attribution.md']:source(p)
 report=['# 五站技术归因：证据与论文讨论素材','', '## 1 决策机会是否被约束压缩','|站点|状态数|唯一合法动作%|可选状态数|可选状态p≥0.99%|可选状态p<0.9%|','|---|---:|---:|---:|---:|---:|']
 for r in site_rows:report.append(f"|{r['site']}|{r['states']}|{r['forced_pct']:.2f}|{r['choice']}|{r['choice_p_ge_099_pct']:.2f}|{r['choice_p_lt_09_pct']:.2f}|")
 report+=['','唯一合法动作可直接解释该状态不能改变动作，但不能解释可选状态的弱响应。can_irrigate/can_fertilize是原mask提供的机会，不代表有农艺需求；不包含反事实最优动作信息。','', '## 2 概率变化是否被argmax掩盖','仅使用预报输入实际改变且多合法动作的状态；三次shuffle为嵌套重复，不做独立显著性检验。','', '|站点|原top概率层|置换组合数|动作变化%|平均TV|','|---|---|---:|---:|---:|']
 for r in final:
  if r['variant_family']=='shuffle' and r['stratum']=='confidence':report.append(f"|{r['site']}|{r['group']}|{r['changed_input_trials']}|{r['action_change_pct']:.4f}|{r['TV_mean']:.6f}|")
 report+=['','TV同时考察整个动作概率分布。低TV说明不只是argmax不敏感；需逐置信度层核对，不能用总体均值掩盖少数关键状态。缺少完整向量，不能恢复精确top1-top2间隔或熵。保守稳定证据使用p_top>0.5且最大概率变化<p_top−0.5，仅是充分条件。','', '## 3 机制归因矩阵','|归因项目|证据性质|范围与结论|','|---|---|---|','|动作约束压缩机会|直接结构证据|五站原mask，量化强制与可选；不能解释全部弱响应|','|预报通道概率响应弱|固定状态干预证据|五站分层TV及动作改变，仅限归档状态与预报破坏|','|输出确定性阻止argmax切换|充分条件与描述证据|可计算保守间隔；不意味着低置信度状态一定有收益|','|信息本身冗余|未识别|弱响应不能区分无需预报与没学会预报|','|关键决策场景覆盖不足|候选解释|SY增强已确认注入，但天气范围不等于动作收益差异覆盖|','|固定预算下学习暴露分散|描述支持、因果未识别|SY实际20条DOY序列；平均36.4episode/序列，不能以90文件推断只学8次|','|策略固定化与后期退化|观察证据|SY增强检查点及五站冻结日程，不能确定优化器病因|','|奖励与操作筛选目标不一致|源码结构证据|SY现有按量成本无独立事件成本；未验证加成本的训练改善|','|策略确实错失更好操作|局部反事实证据|仅SY指定seed、年份、事件，不能套到五站增强组|','|正确预报未产生闭环增益|局部闭环证据|仅SY0/1/3与2014/2018，零输入不是无预报重训模型|', '', '## 4 建议论文叙述','先报告五站效果与资源权衡，再报告约束机会和预报概率响应，最后用SY案例解释保守决策、多余小灌和后期漂移。结果写数值，讨论写候选机制与替代解释。不要将同一弱响应结果重复包装成多个独立病因。','“在当前训练与决策合同下，天气扩展未形成一致的综合收益。动作约束减少了可调整机会，但可选状态中的预报扰动仍呈弱响应；因而，仅由约束锁定不足以解释这一现象。SY局部诊断进一步揭示策略固定化、退化及可避免操作，但信息冗余与学习不足尚未被因果分离。”','', '## 5 收口边界','本轮仅既有记录再分析，不新增训练或模拟。机制证据分级，不承诺唯一根因。所有结论限定具体模型、年份和输入破坏方式。']
 (OUT/'report_zh.md').write_text('\n'.join(report),encoding='utf-8')
 (OUT/'provenance.json').write_text(json.dumps(HASH,indent=2),encoding='utf-8')
 verification=dict(models=len(plan['models']),traces=sum(len(m['years']) for m in plan['models']),original_states=sum(g['states'] for g in opportunities.values()),unique_choice_states=len(unique),perturbation_rows=rows_read,training_runs=0,dssat_runs=0,all_frozen_trace_hashes_match=True)
 (OUT/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8');print(json.dumps(site_rows));print(json.dumps(verification))
if __name__=='__main__':main()
