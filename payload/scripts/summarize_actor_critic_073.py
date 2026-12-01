"""Finalize 072/073 with explicit ties and sign-uncertainty; no simulations."""
from pathlib import Path
import json,csv,statistics,hashlib
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/five_site_actor_critic_072_20261029_attempt02'
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def main():
 assert load(OUT/'verification.json')['simulation_runs']==35
 with (OUT/'paired_MC_results.csv').open(encoding='utf-8-sig') as f:pairs=list(csv.DictReader(f))
 with (OUT/'site_mechanism_summary.csv').open(encoding='utf-8-sig') as f:old=list(csv.DictReader(f))
 rr=[];adjustments=[]
 for r in old:
  site=r['site'];d=[float(x['delta_MC_return']) for x in pairs if x['site']==site];td=float(r['delta_TD_score'])
  if all(abs(x)<1e-9 for x in d):status='sampled_returns_tied_TD_differs'
  elif min(d)<0<max(d):status='sampled_sign_uncertain'
  elif min(d)>0 and td<0 or max(d)<0 and td>0:status='consistent_sampled_sign_opposes_TD'
  else:status='sampled_direction_agrees_with_TD'
  rr.append(dict(site=site,target_step=r['target_step'],original_action=r['original_action'],alternative_action=r['alternative_action'],original_probability=r['original_probability'],alternative_probability=r['alternative_probability'],mean_delta_MC_return=r['mean_delta_MC_return'],min_delta_MC_return=r['min_delta_MC_return'],max_delta_MC_return=r['max_delta_MC_return'],delta_TD_score=r['delta_TD_score'],classification=status,mean_delta_yield=r['mean_delta_yield'],mean_delta_I=r['mean_delta_I'],mean_delta_N=r['mean_delta_N']))
  for rep in range(3):
   a=load(OUT/f'{site}_original_{rep}/result.json');b=load(OUT/f'{site}_alternative_{rep}/result.json');target=a['target_step']
   with (OUT/f'{site}_original_{rep}/eval_100000_2014_steps.jsonl').open() as f:aa=[json.loads(x) for x in f]
   with (OUT/f'{site}_alternative_{rep}/eval_100000_2014_steps.jsonl').open() as f:bb=[json.loads(x) for x in f]
   changes=[dict(step=x['step'],original_I=x['I'],alternative_I=y['I'],original_N=x['N'],alternative_N=y['N']) for x,y in zip(aa,bb) if x['action']!=y['action']]
   adjustments.append(dict(site=site,rep=rep,post_target_changes=[x for x in changes if x['step']>target],all_action_changes=changes,next_observation_max_difference=max(abs(x-y) for x,y in zip(aa[target+1]['obs'],bb[target+1]['obs'])),next_value_difference=b['probe']['Vnext']-a['probe']['Vnext']))
 with (OUT/'site_mechanism_summary_final_073.csv').open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
 (OUT/'continuation_adjustments_073.json').write_text(json.dumps(adjustments,ensure_ascii=False,indent=2),encoding='utf-8')
 report=['# 五站actor–critic机制探针：最终解释','', '## 方法和覆盖','全部40模型/400年度轨迹/46480状态离线核查已完成；实际反事实为每站seed0、2014年一个预定状态、两个相邻合法灌溉剂量、各3次随机策略续演。5次基线+30次分支，共35次；这不是全部失败seed的根因检验。','prefix状态完全一致；原/替代分支使用同一冻结模型和成对随机数，目标后闭环状态和操作允许变化。保留原资源阻断记录，未新增训练。','', '## 核心结果','|站点|原→替代灌溉量mm|平均Δ实际回报|Δ一步TD|解释|','|---|---:|---:|---:|---|']
 labels={'sampled_returns_tied_TD_differs':'三次实际回报等价，TD仍区分','sampled_sign_uncertain':'三次收益差跨零，排序证据不足','consistent_sampled_sign_opposes_TD':'三次样本方向与TD相反，局部不一致线索','sampled_direction_agrees_with_TD':'三次样本收益方向与TD一致'}
 for r in rr:report.append(f"|{r['site']}|{int(r['original_action'])//4*15}→{int(r['alternative_action'])//4*15}|{float(r['mean_delta_MC_return']):.6f}|{float(r['delta_TD_score']):.6f}|{labels[r['classification']]}|")
 report+=['','Δ=替代−原。一步TD=r+gamma V(s′)，不是Q网络输出，也不是原训练GAE。3次MC是有限采样，不作高置信度全局排序。','', '## 具体技术解释','1. HL、FQ探针没有表现出明显方向性TD误排；不能由此排除其他状态/seed的critic问题。','2. SY收益差跨零，不能用平均为负直接确认排序；需要报告范围，而不是只展示均值。','3. LC与YC整季回报、产量和总投入均相同，但灌溉时点发生调整。LC三次中，目标step35增加15mm，后续step49少灌15mm；表明闭环后续补偿使局部动作成本不等于最终边际成本。YC也存在后续剂量/时点调整，见完整差异文件。','4. LC下一观测发生变化，但V(s′)数值完全相同，TD差仅为15mm即时成本−0.0165，而整季差为0。这支持该局部价值分数未反映后续补偿的线索，不能据此断言网络饱和或确定具体训练病因。','5. actor给替代动作低概率，本轮没有发现三次都为正的替代收益；不能声称已经证明“知道好动作但不探索”。','', '## 对论文结论的修正','没有发现五站一致的、有益动作被critic反向排序的证据。局部长期后续补偿、价值分数辨别与采样不确定性具有站点差异。保守策略、预报依赖弱和增强收益不稳定，不能统一归因为critic失败。','预报组诊断不等同增强组因果分析；同一seed0单年探针不代表站点全部8seed，尤其不能据此排除其他失败seed病因。','', '## 质量与分类说明','五站原始基线复现和Summary.OUT闭合通过，冻结模型/轨迹/原脚本哈希未变。旧site_mechanism_summary.csv的ranking_sign_agreement以布尔比较处理零差，会把“零差与负差”误记为同向；该字段不得用于论文。最终表明确区分等价、跨零、方向一致和相反，原表保留以便追溯。','本轮到此收口，不依据结果追加样本或更换事件。']
 (OUT/'final_report_073_zh.md').write_text('\n'.join(report),encoding='utf-8')
 resource=[]
 for p in OUT.glob('*_resources.json'):
  r=load(p)
  if 'minimum_host_available_MiB' in r:resource.append(r['minimum_host_available_MiB'])
 status=dict(status='completed',offline_models=40,offline_states=46480,total_simulations=35,reused_simulations=2,new_simulations_073=33,training_runs=0,minimum_host_available_MiB=min(resource),final_report='final_report_073_zh.md',final_summary='site_mechanism_summary_final_073.csv')
 (OUT/'completion_status_073.json').write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
 manifest={}
 for p in [Path(__file__),ROOT/'prompt_02/073_resume_five_site_critic_probe.md',OUT/'site_mechanism_summary_final_073.csv',OUT/'final_report_073_zh.md',OUT/'continuation_adjustments_073.json']:manifest[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
 (OUT/'final_provenance_073.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(json.dumps(status));print(json.dumps(rr))
if __name__=='__main__':main()
