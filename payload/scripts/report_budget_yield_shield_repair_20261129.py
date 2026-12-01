from pathlib import Path
from datetime import date
import json,hashlib,html
import pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'results/budget_yield_shield_repair_20261129'
status=json.loads((O/'status.json').read_text());budget=json.loads((O/'fixed_budget.json').read_text());d=pd.read_csv(O/'case_results.csv');assert status['status']=='complete' and len(d)==4
checks=[];counts={}
for p in O.rglob('result.json'):
 v=json.loads(p.read_text());counts[v['status']]=counts.get(v['status'],0)+1
 if v['status']=='ok' and 'budget_mm' in v:
  records=json.loads((R/v['records_path']).read_text());spent=0
  for x in records:
   spent+=x['applied']//4*15;assert spent==x['spent_mm'] and spent<=v['budget_mm']
  assert spent==v['irrigation'] and v['nitrogen']==0
  checks.append(str(p.relative_to(O)))
for p in (O/'cases').glob('*/weather/*/provenance.json'):
 v=json.loads(p.read_text());assert hashlib.sha256((R/v['forecast_file']).read_bytes()).hexdigest()==v['sha256']
 assert (date.fromisoformat(v['known_through'])-date.fromisoformat(v['today'])).days==v['horizon_days']-1
assert budget['budget_mm']==120 and not budget['target_year_results_used']
audit=dict(status='PASS',effect_gate=status['effect_gate'],expand=False,original_files_modified=False,budget_enforced_rollouts=len(checks),saved_simulation_results=counts,fixed_budget_mm=120,no_new_training=True,no_full_season_rolling_launched=True)
(O/'delivery_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
facts=[
 '完成历史预算估计和4个固定案例的安全筛选器修复验证；技术门禁通过，效果门禁失败，停止在案例阶段，不扩大站点/模型，不进行四年完整滚动。',
 '固定预算为120 mm，来自2004—2013中隔离2012后的9个历史年原DQN灌溉中位数。所有已执行水量与未来续接逐日核对该固定上限，不能每次重规划重置账本。历史中位数是本轮明确预设的实验设计，不是文献最优值，也不等于每个目标年原模型实际投入。',
 '新增安全筛选：每个合法当日剂量分别在7天和14天真实预报加窗外历史补全天气下推演至季末，同时要求两种推演中籽粒产量不低于同状态参考、水量不增加；另保留7天胁迫、AW与生物量门槛。候选此后都由同一个预算保护原DQN续接；固定续接策略，不假定后续动作相同。',
 '2015-08-08旧版由0加灌15 mm导致的减产反例，本轮改选0，实际产量4931.71 kg/ha、灌溉105 mm，与参考相同；避免了该反例，但只是回退，不是新收益。2015-06-13也回退0，与参考一致。',
 '2023-05-08仍失败：新筛选器选择45 mm而参考为0。7天补全推演预测增产约0.26 kg/ha；14天补全推演预测增产170.85 kg/ha，两者预测用水均120 mm，因此通过筛选。实际相同续接结果却是5807.73对5886.43 kg/ha，少产78.70 kg/ha；用水120对105 mm，多用15 mm。预算上限有效，但在120 mm上限内仍可能比原模型多投入并减产。',
 '2023-07-31旧轨迹此前已灌150 mm，超过新预算120 mm，故明确标记历史状态不可行，没有回改过去或使用无约束回退。它不能证明新规则从季初执行也会不可行；只是说明新预算不能追溯补救旧轨迹。不能把这一行算作新控制器实际减产。',
 '剩余问题：真实7/14天预报窗口并没有变成全年真实天气；窗口之后仍是历史相似年补全，整季候选收益排序在这个案例里与实际相反。当前结果证明单一补全天气下的终季产量门槛不足以保障实际产量，不证明天气信息无价值，也不证明所有候选均无效。没有用完整真实季节天气参与选择。',
 '这次只验证原两层控制器候选的安全筛选器；未声称已经实现完整上层计划递归安全或完整闭环收益。上层独立基线与完整滚动衔接问题仍需后续解决。N固定0，仅适用于本轮HL DQN，不能直接推广其他模型。',
 '后续若继续，应先处理窗口外不确定性：以少量、事前固定的历史续接情景检验措施是否稳健，并在证据不足时保留原模型动作；不能仅凭单一相似年的极小预测增产进行改投。仍需在独立冻结规则后检验实际保产与节水，不能靠增加人为减产容忍率过关。本轮没有自动执行这项新实验。',
]
note='# 固定预算与籽粒产量筛选器：修复验证结果\n\n'+'\n\n'.join(facts)+'\n\n## 全部案例结果\n\n```text\n'+d.to_string(index=False)+'\n```\n\n## 审计\n\n```json\n'+json.dumps(audit,ensure_ascii=False,indent=2)+'\n```\n\n原脚本与既有结果只读。新增程序：scripts/budget_shield_engine_20261129.py、scripts/run_budget_yield_shield_smoke_20261129.py；实验prompt：prompts/20261129_budget_yield_shield_repair.md。每个预测与实际分支保留decisions.json、result.json、Summary.OUT等，支持缓存恢复。无后台任务继续运行。\n'
(O/'修复验证报告.md').write_text(note,encoding='utf-8')
page='<!doctype html><meta charset="utf-8"><title>固定预算与产量筛选器修复验证</title><style>body{font:16px Arial;line-height:1.7;max-width:1250px;margin:32px auto;padding:0 20px}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccc;padding:6px}.scroll{overflow-x:auto}</style><h1>修复验证完成：效果门禁未通过</h1>'+''.join('<p>'+html.escape(x)+'</p>' for x in facts)+'<div class="scroll">'+d.round(4).to_html(index=False)+'</div><h2>证据文件</h2><ul>'+''.join(f'<li><a href="{x}">{x}</a></li>' for x in ['修复验证报告.md','case_results.csv','fixed_budget.json','status.json','delivery_audit.json'])+'</ul>'
(O/'index.html').write_text(page,encoding='utf-8');print(audit)
