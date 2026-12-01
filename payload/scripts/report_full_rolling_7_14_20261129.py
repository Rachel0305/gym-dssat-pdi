from pathlib import Path
import json,html
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rolling_native_engine_20261129 import R
O=R/'results/full_season_rolling_7_14_20261129';status=json.loads((O/'status.json').read_text());assert status['status']=='complete'
d=pd.read_csv(O/'comparison.csv');assert len(d)==16 and not d.duplicated(['year','arm']).any();assert d.nitrogen.eq(0).all()
delta=[];actionrows=[]
for year in [2023,2014,2015,2016]:
 g=d[d.year==year].set_index('arm');perfect=g.loc['perfect_7_14']
 for ref in ['original','no_future_forecast','rain7']:
  base=g.loc[ref];delta.append(dict(year=year,reference=ref,yield_delta=perfect.yield_kg_ha-base.yield_kg_ha,yield_change_pct=100*(perfect.yield_kg_ha/base.yield_kg_ha-1),water_delta=perfect.irrigation-base.irrigation,water_saving_pct=100*(1-perfect.irrigation/base.irrigation) if base.irrigation>0 else np.nan,WP_ET_delta=perfect.WP_ET-base.WP_ET,score_delta=perfect.score-base.score,strict_joint_pass=perfect.yield_kg_ha>=base.yield_kg_ha and perfect.irrigation<=base.irrigation))
 originals=json.loads((O/str(year)/'controls/branches/original/decisions.json').read_text());orig={x['date']:x for x in originals}
 for arm in ['no_future_forecast','perfect_7_14']:
  root=O/str(year)/arm;verification=json.loads((root/'verification.json').read_text());assert verification['status']=='PASS'
  actual=json.loads((root/'branches/actual_verification/decisions.json').read_text());plans=list((root/'plans').glob('*.json'));daily=list((root/'days').glob('*.json'));assert len(daily)==len(actual)
  assert len(plans)==(len(actual)-1)//14+1
  future_counts={}
  for p in (root/'weather').glob('*/provenance.json'):
   v=json.loads(p.read_text());n=v['horizon_days'];future_counts[n]=future_counts.get(n,0)+1
   cut=pd.Timestamp(v['known_through']);today=pd.Timestamp(v['today']);assert (cut-today).days==(n-1 if n else 0)
  overlap=[x for x in actual if x['date'] in orig]
  actionrows.append(dict(year=year,arm=arm,days=len(actual),plan_updates=len(plans),daily_updates=len(daily),executed_action_changes_vs_original=sum(x['applied']!=orig[x['date']]['applied'] for x in overlap),model_proposal_changes_vs_original=sum(x['proposal']!=orig[x['date']]['proposal'] for x in overlap),overrides_vs_current_model=sum(x['applied']//4!=x['proposal']//4 for x in actual),forecast_horizon_counts=json.dumps(future_counts)))
pd.DataFrame(delta).to_csv(O/'perfect_forecast_effects.csv',index=False);pd.DataFrame(actionrows).to_csv(O/'action_response_audit.csv',index=False)
means=d.groupby('arm')[['yield_kg_ha','irrigation','nitrogen','ETCP','WP_ET','score']].mean();means.to_csv(O/'four_year_means.csv')
labels={'original':'Original DQN','rain7':'7-day rain cancellation','no_future_forecast':'Rolling: current weather only','perfect_7_14':'Rolling: perfect 7/14-day forecast'};colors={'original':'#333333','rain7':'#65A7CF','no_future_forecast':'#DD9B3C','perfect_7_14':'#259D68'}
fig,axes=plt.subplots(1,3,figsize=(14,4))
for ax,col,label in zip(axes,['yield_kg_ha','irrigation','WP_ET'],['Actual grain yield (kg/ha)','Irrigation (mm)','WP_ET (kg/m³)']):
 for arm,name in labels.items():
  z=d[d.arm==arm].sort_values('year');ax.plot(z.year,z[col],marker='o',label=name,color=colors[arm])
 ax.set(ylabel=label,xticks=[2014,2015,2016,2023]);ax.grid(axis='y',alpha=.2)
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False);fig.tight_layout(rect=(0,0,1,.83))
for ext in ['png','pdf']:fig.savefig(O/f'actual_comparison.{ext}',dpi=180)
plt.close(fig)
q=pd.DataFrame(delta);vsorig=q[q.reference=='original'];vsblind=q[q.reference=='no_future_forecast']
note='# HL完整生长季7/14天滚动结果\n\n固定DQN seed3最终100000步，2023/2014/2015/2016四年，每日7天、每14天重规划，均完成独立实际天气全轨迹核验。不训练；N固定原0投入，因此不声称节氮，PFP_N不定义。\n\n## 全部实际指标\n\n'+d.to_string(index=False)+'\n\n## 完美预报相对同控制器无未来预报\n\n'+vsblind.to_string(index=False)+'\n\n## 相对原DQN\n\n'+vsorig.to_string(index=False)+'\n\n## 四年算术均值\n\n'+means.to_string()+'\n\n只有实际产量不下降且灌溉不增加的年份可记为联合达标。与原雨量取消规则相比变好不等于天气信息本身有效；应优先看相同控制器的有/无未来预报对照，再看相对原DQN的水产量权衡。均值改善不代表每年达标，四年探索不作统计泛化声明。\n\n## 信息与执行边界\n\n完美7天/14天均包含当天，已知截至t+6/t+13；窗外目标年实际天气不提供给决策模拟，DTW用2004—2013历史池并隔离既有2012异常，SRAD替代ET0的原型偏差仍保留。无未来预报控制器只知当天及过去气象，之后来自相同历史池。两者候选、门槛、模型和掩码相同。\n\n上层以当前真实执行历史为起点比较整季原模型继续控制与三种阈值计划，预测保产且水氮不增后再选最少水。实际执行14天后重新规划，不再切回原模型到季末。下层每天用当前窗口做原生7天模拟，只提交选择分支首日，其余预测步不执行。首日及首次改变动作独立实际一步核验通过，季末另用完整实际天气和全部已执行动作回放，逐日状态与提交轨迹一致。\n\n网络没有直接新增天气或剩余时间输入，辅助控制器使用预报并覆盖灌溉动作；后续模型建议可能随实际状态变化。action_response_audit.csv分别统计模型建议变化、执行变化与覆盖次数，避免混淆。所有指标来自实际完整季节回放，ETCP取匹配Summary.OUT；原始模型/既有图件不改。\n\n模型只限一站一seed；历史年份曾参与模型评估及其他规则研究，不称外部独立试验。计划仍是未校准有限阈值网格，不是NSGA-III全文复现。原始日历、动作掩码和预算不变。\n'
mp=means.loc['perfect_7_14'];mb=means.loc['no_future_forecast'];mo=means.loc['original']
findings=f'四年均值：完美预报相对相同控制器无未来预报，产量变化{100*(mp.yield_kg_ha/mb.yield_kg_ha-1):+.2f}%，灌溉变化{mp.irrigation-mb.irrigation:+.2f} mm（节水{100*(1-mp.irrigation/mb.irrigation):.2f}%）；但逐年严格联合达标为0/4，均值收益不能替代逐年保产。相对原DQN，均产变化{100*(mp.yield_kg_ha/mo.yield_kg_ha-1):+.2f}%，灌溉变化{mp.irrigation-mo.irrigation:+.2f} mm（增加{100*(mp.irrigation/mo.irrigation-1):.2f}%），并未实现总体节水。2014/2015在用水不增时产量提高，2023/2016不满足联合门槛；没有一年相对原DQN实现用水严格减少且产量不降。天气信息改变了控制动作，但当前控制器尚未稳定实现保产节水。'
note=note.replace('## 全部实际指标','## 结论\n\n'+findings+'\n\n## 全部实际指标')
note+='\n## 技术修复记录\n\n2016实际起点为4月30日，原写死的5月1日历史匹配起点导致空窗口，已修复为min(实际起点, 5月1日)，有/无预报两组一致。其他三年匹配窗口不变并复用缓存。failure.json保留该历史报错，status.json及delivery_audit.json记录最终完成与核验状态。详见technical_notes.md；原始天气和模型未修改。\n'
(O/'试验报告.md').write_text(note,encoding='utf-8')
audit=dict(status='PASS',complete_years=4,arms=4,all_full_trajectory_checks_pass=True,strict_joint_years_vs_original=int(vsorig.strict_joint_pass.sum()),strict_joint_years_vs_no_future=int(vsblind.strict_joint_pass.sum()),no_training=True,no_claim_of_nitrogen_saving=True)
(O/'delivery_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
page='<!doctype html><meta charset="utf-8"><title>HL完整季节7/14天滚动试验</title><style>body{font-family:Arial,sans-serif;max-width:1300px;margin:30px auto;padding:0 20px}img{width:100%}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:6px}</style><h1>HL：完整生长季7/14天滚动</h1><p>DQN seed3固定100000步，N=0，未训练。所有指标均为实际天气下完整轨迹核验结果。无未来预报对照知道当天气象，相同控制器其余设置不变。</p><a href="试验报告.md">完整报告</a> · <a href="comparison.csv">完整指标CSV</a> · <a href="perfect_forecast_effects.csv">预报增益CSV</a><img src="actual_comparison.png"><h2>实际指标</h2>'+d.round(3).to_html(index=False)+'<h2>相同控制器：完美预报减去无未来预报</h2>'+vsblind.round(3).to_html(index=False)+'<h2>完美预报减去原DQN</h2>'+vsorig.round(3).to_html(index=False)
page=page.replace('<h2>实际指标</h2>','<h2>结论</h2><p>'+html.escape(findings)+'</p><h2>实际指标</h2>')
(O/'index.html').write_text(page,encoding='utf-8');print(audit);print(findings);print(vsorig.to_string(index=False));print(vsblind.to_string(index=False))
