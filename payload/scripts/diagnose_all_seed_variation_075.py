"""All-120 seed result diagnosis. No training/model/simulator imports."""
from pathlib import Path
import csv,json,statistics,math,hashlib,collections
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/all_seed_diagnosis_075_20261029_attempt02';HASH={}
def source(p):
 p=Path(p)
 if not p.is_absolute():p=ROOT/p
 assert p.resolve().is_relative_to(ROOT)
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(65536),b''):h.update(b)
 HASH[p.relative_to(ROOT).as_posix()]=h.hexdigest();return p
def table(p):
 with source(p).open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def write(name,rows):
 with (OUT/name).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def f(r,k):return float(r[k])
def main():
 OUT.mkdir(exist_ok=False)
 policies=list(table('results/three_route_results_126_20261027/policy_120.csv'));annual=list(table('results/three_route_results_126_20261027/annual_reference_risk_1200.csv'))
 assert len(policies)==120 and len(annual)==1200
 opportunities={(r['site'],int(r['seed'])):r for r in table('results/five_site_attribution_071_20261029_attempt02/per_model_opportunities.csv')}
 response={(r['site'],int(r['seed'])):r for r in table('results/forecast_policy_response_127_20261027/policy_variant_160.csv') if r['variant']=='shuffle_0'}
 values={(r['site'],int(r['seed'])):r for r in table('results/five_site_actor_critic_072_20261029_attempt02/all_model_value_summary.csv')}
 legacy={(r['site'],r['regime'],int(r['seed'])):r for r in table('results/benefit_reliability_066_20261019/primary_policy_table_80.csv')}
 plan=json.loads(source('results/forecast_policy_response_127_20261027/frozen_plan.json').read_text());models={(m['site'],int(m['seed'])):m for m in plan['models']}
 results=[];groups=[];decomposition=[];contrasts=[]
 metrics=['grain_yield_kg_ha','total_irrigation_mm','total_n_kg_ha']
 for site in ['SY','HL','LC','YC','FQ']:
  for regime in ['historical','augmented','forecast']:
   pp=[p for p in policies if p['site']==site and p['regime']==regime];aa=[a for a in annual if a['site']==site and a['regime']==regime];assert len(pp)==8 and len(aa)==80
   group=dict(site=site,regime=regime,seeds=8)
   for metric in metrics:
    vv=[f(p,metric) for p in pp];mu=statistics.mean(vv);sd=statistics.stdev(vv)
    group.update({metric+'_mean':mu,metric+'_sd':sd,metric+'_min':min(vv),metric+'_max':max(vv),metric+'_cv':sd/abs(mu) if mu else ''})
    grand=statistics.mean(f(a,metric) for a in aa);byseed={s:statistics.mean(f(a,metric) for a in aa if int(a['seed'])==s) for s in range(8)};byyear={y:statistics.mean(f(a,metric) for a in aa if int(a['year'])==y) for y in range(2014,2024)}
    total=sum((f(a,metric)-grand)**2 for a in aa);ssseed=10*sum((v-grand)**2 for v in byseed.values());ssyear=8*sum((v-grand)**2 for v in byyear.values());ssinter=sum((f(a,metric)-byseed[int(a['seed'])]-byyear[int(a['year'])]+grand)**2 for a in aa)
    assert abs(total-ssseed-ssyear-ssinter)<max(1e-6,total*1e-8)
    decomposition.append(dict(site=site,regime=regime,metric=metric,total_SS=total,seed_fraction=ssseed/total if total else '',year_fraction=ssyear/total if total else '',interaction_fraction=ssinter/total if total else ''))
   group.update(gain=sum(p['gain']=='True' for p in pp),saving=sum(p['saving']=='True' for p in pp),N3=sum(p['N3']=='True' for p in pp),fixed=sum(p['fixed_full_sequence']=='True' for p in pp),yield_floor_fail=sum(p['N1']=='False' for p in pp));groups.append(group)
   for p in pp:
    seed=int(p['seed']);a=[x for x in aa if int(x['seed'])==seed];assert len(a)==10
    tags=[]
    if p['N1']=='False':tags.append('mean_yield_below_reference_95pct')
    if f(p,'total_irrigation_mm')>f(p,'reference_I')+1e-8:tags.append('irrigation_above_reference')
    if f(p,'total_n_kg_ha')>f(p,'reference_N')+1e-8:tags.append('nitrogen_above_reference')
    if f(p,'small_15mm_fraction')>2/3:tags.append('small_irrigation_share')
    if f(p,'frequency_ratio_expert')>1.5:tags.append('operation_frequency')
    if p['fixed_full_sequence']=='True':tags.append('fixed_schedule_behavior')
    dominators=[q['seed'] for q in pp if f(q,'grain_yield_kg_ha')>=f(p,'grain_yield_kg_ha') and f(q,'total_irrigation_mm')<=f(p,'total_irrigation_mm') and f(q,'total_n_kg_ha')<=f(p,'total_n_kg_ha') and any(sign*(f(q,k)-f(p,k))>1e-8 for k,sign in [(metrics[0],1),(metrics[1],-1),(metrics[2],-1)])]
    r=dict(p);r.update(diagnostic_tags=';'.join(tags),same_group_dominating_seeds=';'.join(dominators),annual_loss_over_5pct=sum(x['loss_over_5pct']=='True' for x in a),worst_annual_yield_delta_pct=min(f(x,'yield_delta_pct') for x in a),diagnostic_scope='descriptive; no causal root assigned')
    modelpaths=[];identity='not_verified'
    if regime=='forecast':
     m=models[(site,seed)];modelpaths=[m['model']];assert source(ROOT/m['model']) and HASH[m['model']]==m['model_sha256'];identity='127_sha_verified'
     o=opportunities[(site,seed)];z=response[(site,seed)];v=values[(site,seed)]
     r.update(forced_state_fraction=int(o['forced'])/int(o['states']),shuffle0_action_change_rate=z['action_change_rate_given_changed_input'],shuffle0_TV=z['TV_mean_eligible'],value_behavior_MAE=v['MAE_against_deterministic_behavior_return'],critic_replay_scope='073:seed0/2014 one state' if seed==0 else 'missing')
    else:
     event=Path(legacy[(site,regime,seed)]['event_source']);event=event if event.is_absolute() else ROOT/event
     # Search only the explicitly referenced experiment ancestor model folders.
     for parent in [event.parent,event.parent.parent,event.parent.parent.parent,event.parent.parent.parent.parent]:
      if not parent.resolve().is_relative_to(ROOT):continue
      md=parent/'models'
      if md.is_dir():modelpaths.extend(str(x.relative_to(ROOT)).replace('\\','/') for x in md.rglob(f'*seed{seed}*100000.zip'))
     modelpaths=sorted(set(modelpaths));r.update(forced_state_fraction='',shuffle0_action_change_rate='',shuffle0_TV='',value_behavior_MAE='',critic_replay_scope='missing')
    r.update(model_candidates=';'.join(modelpaths),model_identity=identity)
    results.append(r)
  hist=next(g for g in groups if g['site']==site and g['regime']=='historical')
  for route in ['augmented','forecast']:
   group=next(g for g in groups if g['site']==site and g['regime']==route)
   for metric in metrics:
    delta=group[metric+'_mean']-hist[metric+'_mean'];pooled=math.sqrt((group[metric+'_sd']**2+hist[metric+'_sd']**2)/2)
    contrasts.append(dict(site=site,route=route,metric=metric,mean_difference=delta,pooled_seed_sd=pooled,difference_over_seed_sd=delta/pooled if pooled else '',interpretation='descriptive standardized contrast; not paired seed trajectory'))
 write('all_120_seed_diagnosis.csv',results);write('site_route_seed_variation_15.csv',groups);write('seed_year_SS_decomposition_45.csv',decomposition);write('route_vs_seed_scale_30.csv',contrasts)
 report=['# 全seed差异与失败诊断','', '## 口径','覆盖五站×历史/增强/预报×8seed，120策略与1200年度端点；使用126统一版本，旧233筛选不能混用。固定日程单列行为，不自动判失败；收益、资源、操作及风险分列，诊断标签可重叠。','', '|站点|路线|均产|seed产量SD|产量范围|底线未过|固定日程|N3|','|---|---|---:|---:|---|---:|---:|---:|']
 for g in groups:report.append(f"|{g['site']}|{g['regime']}|{g[metrics[0]+'_mean']:.1f}|{g[metrics[0]+'_sd']:.1f}|{g[metrics[0]+'_min']:.1f}–{g[metrics[0]+'_max']:.1f}|{g['yield_floor_fail']}/8|{g['fixed']}/8|{g['N3']}/8|")
 report+=['','N3沿用126：产量不低于参照95%、水氮均不高于参照、小灌占比≤2/3、频率比≤1.5；不是唯一成功标准，不包含固定日程否决。','', '## 机制证据分层','1. 种子差异：按组报告波动与年度风险；同组Pareto支配只描述现有候选的资源权衡，不证明被支配策略没有学习。','2. seed/年份/交互平方和为固定样本描述分解，不作独立残差的显著性检验；交互残差同时包括种子×年份响应及数值变化。','3. 路线均值差与seed SD比较，判断路线效应是否小于个体波动尺度；不是显著性判断，也不将同编号seed当共同天气轨迹配对。','4. 预报40模型已合并可选机会、扰动和离线价值信息。全量V误差参照确定性行为回报，不直接证明critic失效。','5. 073实际反事实仅覆盖预报5个seed0；不可推广到其余115策略或天气增强组。完整全seed回放仍是缺口，不假称本轮完成。','6. 历史/增强模型仅从原事件来源邻近models目录查候选，未经SHA与实际评估匹配的路径不能用于回放。候选为空不等于模型不存在，需正式来源清单。','', '## 下一批证据补齐顺序','先核实历史/增强80模型的正式索引与观测/mask合同，补齐全seed可选状态和检查点诊断；然后统一预选阶段、水氮候选及年份，估算并冻结回放总季数，再做小批基线冒烟。不能把本轮120行结果表称作120模型critic机制验证。','目标是解释站点/路线/seed差异，不以找出唯一病因为收口门槛。不新增训练，不自动启动未预算的大批模拟。']
 (OUT/'report_zh.md').write_text('\n'.join(report),encoding='utf-8')
 for p in ['scripts/diagnose_all_seed_variation_075.py','prompt_02/075_all_seed_variation_failure_diagnosis.md']:source(p)
 (OUT/'source_sha256.json').write_text(json.dumps(HASH,indent=2),encoding='utf-8');validation=dict(policies=len(results),annual_rows=len(annual),site_route_groups=len(groups),variance_decompositions=len(decomposition),new_training_runs=0,new_simulations=0,forecast_model_hashes_verified=40,mechanism_replay_coverage=5)
 (OUT/'verification.json').write_text(json.dumps(validation,indent=2),encoding='utf-8');print(json.dumps(validation));print(OUT)
if __name__=='__main__':main()
