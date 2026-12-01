"""Update cloned source slides in place; preserve template geometry/theme/styles."""
from pathlib import Path
from copy import deepcopy
import json,hashlib
import pandas as pd
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.oxml.ns import qn
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/ppt_results_update_064'
p=Presentation(OUT/'template_expanded.pptx')
source=Presentation(ROOT/'references/组会-6-1012.pptx')
def text(sl,idx,value):
 tf=sl.shapes[idx].text_frame
 prototypes=[deepcopy(x._p) for x in tf.paragraphs]
 for item in list(tf._txBody):
  if item.tag==qn('a:p'):tf._txBody.remove(item)
 for j,line in enumerate(value.split('\n')):
  para=deepcopy(prototypes[min(j,len(prototypes)-1)])
  runs=para.findall(qn('a:r'))
  if not runs:
   from pptx.oxml.xmlchemy import OxmlElement
   run=OxmlElement('a:r');t=OxmlElement('a:t');run.append(t);para.append(run);runs=[run]
  for old in runs[1:]:para.remove(old)
  for old in list(para):
   if old.tag in [qn('a:br'),qn('a:fld')]:para.remove(old)
  t=runs[0].find(qn('a:t'));t.text=line
  tf._txBody.append(para)
def edits(sl,items):
 for idx,value in items.items():text(sl,idx,value)
def replace_chart(c,d):
 ext=c._chartSpace.find(qn('c:externalData'))
 if ext is not None:
  rid=ext.get(qn('r:id'))
  if c.part.rels[rid].is_external:
   c._chartSpace.remove(ext)
   c.part.drop_rel(rid)
 c.replace_data(d)
means=pd.read_csv(ROOT/'2V02/deliverables/seed_means.csv')
cohort=pd.read_csv(OUT/'current_2V02_cohort_comparison.csv').set_index('site')
def chart(sl,site):
 d=CategoryChartData();d.categories=[str(x) for x in range(8)]
 for regime,name in [('historical','未增强'),('augmented','天气增强')]:
  q=means[(means.site==site)&(means.regime==regime)].sort_values('seed')
  d.add_series(name,q.grain_yield_kg_ha.tolist())
 c=sl.shapes[2].chart;replace_chart(c,d)
 c.value_axis.minimum_scale=0;c.value_axis.maximum_scale=None;c.value_axis.major_unit=None
def note(sl,value):sl.notes_slide.notes_text_frame.text=value
# Original overview (1).
s=p.slides[0]
edits(s,{0:'研究范围：五站双域八种子均已完成',14:'八种子（已补齐）',16:'未增强 seed0、6；增强 seed5 通过',22:'八种子（已补齐）',24:'未增强 4 个通过；增强组无候选',32:'增强 seed5 通过；精确 WP_ET 已补齐',40:'未增强 seed5、6、7；增强组无候选',44:'八种子（含 seed7）',48:'冻结口径：未增强／增强各 seed4'})
note(s,'完成状态：80个100K策略，2014—2023共800个年度端点。通过名单使用原233冻结参照与1V01端点；2V02统计另列。FQ修订五情景筛选尚缺同步修正AUTO+external-N对照。')
# Replace outdated feasibility page (2), no new layout.
s=p.slides[1]
edits(s,{0:'天气输入已补齐：SY、LC 八种子增强训练完成',3:'补充师兄提供的气象站数据，完成缺失值标记、天气处理与验证；通过小样本检查后，已完成 8 个 seed 的 100K 训练。',7:'使用补充站点数据处理稀疏降雨与缺测问题；已完成 8 个 seed 的 100K 训练，并保存逐日过程、管理事件和独立 PNG 图。',10:'SY、LC 各有未增强／增强两组 8 个 seed；本次汇报补齐结果，不再沿用“暂不能增强”的旧结论。',11:'数据依据：sylc_external_weather_059／060；主统计使用 2V02 的 100K 端点。'})
note(s,'来源：results/sylc_external_weather_059/queue_status.json、各种子completion_audit.json；results/sylc_external_weather_060/final_QA.json；2V02/MODEL_REGISTRY.csv。缺失值大于30000按缺失处理；不把补充辐射数据都称作直接观测。')
# Rule slide unchanged (3).
note(p.slides[2],'沿用原PPT全部233门槛；不放宽SY、LC或FQ的操作/年际要求。三类非Null常规参照包括Expert、Recorded和AUTO+external N，资源锚定Expert。站点锚点：SY历史0、LC历史0、HL历史5、YC增强5、FQ增强4。筛选为事后探索，不是预注册或统计显著性检验。')
# HL original 4.
s=p.slides[3];chart(s,'HL')
edits(s,{9:'2V02：同站同验证年份的描述性对照；低投入伴随均产下降，不能仅按产量判断。'})
note(s,'2V02/deliverables/seed_means.csv；冻结233筛选：历史seed5、6、7；增强0/8。增强−未增强：Y−324.00 kg/ha，I−28.875 mm，N−11.5 kg/ha，WP_ET−0.048375 kg/m³。')
# YC original 5.
s=p.slides[4];chart(s,'YC')
edits(s,{5:'产量 8149 kg/ha\n灌溉 165 mm；氮 240 kg/ha\nWP_ET 2.249 kg/m³',8:'精确 ETCP／WP_ET 已补齐 16 个策略 × 10 年；seed5 特例不能代表整组改善。'})
note(s,'2V02 YC精确WP_ET160/160。观察年，不包含额外heldout-WGEN情景。筛选未用WP_ET，因此补齐指标本身不改变通过名单。增强组Y6328.51对历史6575.70，WP_ET1.86625对1.930875。')
# FQ original 6 uses corrected endpoints, not old zero year.
s=p.slides[5];chart(s,'FQ')
edits(s,{0:'FQ：补齐 seed7；修正天气后均产小幅提高',1:'seed0—7 的十年平均产量（2V02；kg/ha）',5:'4/8 个 seed 增产\n均产差 +61 kg/ha',6:'增强 seed4（修订值）',7:'8181 kg/ha；225 mm\n施氮 240 kg/ha',8:'较同 seed 未增强：\n产量 +234 kg/ha；\n灌溉 +150 mm，氮 +24 kg/ha',9:'2018 年已用修正 TMIN 天气回放；原冻结名单与修订版统计分开，不能沿用旧 0 产量。'})
note(s,'全部16个FQ策略100K的2018端点修正，模型未重训。2V02均值：历史7944.68、增强8005.38 kg/ha；I111.1875 vs111.75；N137 vs145。原冻结233全80策略名单中历史4和增强4通过；修订版原AUTO+外施氮对照未同步回放，不能宣称修订五情景门槛已闭环。')
# Original pass table (7).
s=p.slides[6]
edits(s,{0:'80 套策略复核：冻结口径 13 套通过',10:'未增强 seed0、6；增强 seed5',12:'增强新增 1/8 通过；其余受操作／年际门槛限制',16:'未增强 seed0、1、3、5',18:'增强 0/8；多数候选小灌过频或年际操作固定',24:'未增强 0/8；增强 seed5 按原 YC 特例保留',30:'未增强 3/8；增强 0/8',34:'未增强 seed4；增强 seed4',36:'补全未增强筛选后新增 seed4；seed7 操作未过关',37:'名单沿用 1V01 端点与 233 冻结参照；FQ 修订五情景筛选尚待补齐 AUTO+外施氮对照。'})
note(s,'完整80策略复核：results/ppt_results_update_064/all_80_frozen_reference_screen.csv；13行passed_seeds_frozen_reference.csv。原48策略11通过，新增32策略贡献SY增强5与FQ历史4，共13；不是65策略12通过。敏感性：小灌<=1/2，11/80；次数<=专家1倍，7/80。FQ原冻结与修订版不同口径不混用。')
# Original conclusions (8).
s=p.slides[7]
edits(s,{4:'均产分别下降约 482／329 kg/ha；SY 增强 seed5 通过，LC 增强无候选。',8:'增强均产下降约 324 kg/ha，投入也下降；未增强 3 个候选，增强 0 个。',12:'增强均产下降约 247 kg/ha；seed5 按特例保留，不能解释为年际天气适应。',16:'修订版 4/8 个 seed 增产，均产仅多 61 kg/ha；投入略增，尚无整组优势证据。',17:'总体结论：可找到站点候选，但五站均不能据此宣称天气增强全面有效；筛选属事后探索。'})
note(s,'均值为8个种子各自十年均值再平均，非选出最佳seed的均值。相同编号不是同一天气轨迹的因果配对。没有显著性或跨站排序结论。')
# Duplicated HL layout -> SY/LC pages (9/10).
for idx,site in [(8,'SY'),(9,'LC')]:
 s=p.slides[idx];chart(s,site);r=cohort.loc[site]
 edits(s,{0:('SY：增强组均产下降，seed5 单独通过门槛' if site=='SY' else 'LC：增强均产与效率下降，未筛出候选'),5:f'未增强   {r.historical_grain_yield_kg_ha:.0f} kg/ha\n增强后   {r.augmented_grain_yield_kg_ha:.0f} kg/ha',7:('未增强 2/8  |  增强 1/8' if site=='SY' else '未增强 4/8  |  增强 0/8'),8:(f'均产 −482 kg/ha；\n灌溉 −45.2 mm；\n施氮 −9.5 kg/ha。' if site=='SY' else '均产 −329 kg/ha；\n灌溉 −9.2 mm；\n施氮 +46.5 kg/ha。'),9:('增强 seed5：10085 kg/ha、225 mm、240 kg/ha；整组 WP_ET 下降，不能概括为增强成功。' if site=='SY' else '增强组 WP_ET 2.484 < 2.586，PFP_N 42.22 < 74.57；未增强候选仍是展示重点。')})
 note(s,f'2V02/deliverables/{site}与seed_means.csv；门槛依据原233，新增组results/sylc_augmented_strategy_screen_061。两组均为seed0—7的100K、2014—2023端点。完整I/N/PFP/WP数据另附CSV。')
# FQ duplicate (11) -> completed seed7 year chart.
s=p.slides[10]
d=CategoryChartData();d.categories=[str(y) for y in range(2014,2024)]
annual=pd.read_csv(ROOT/'2V02/deliverables/all_80_policy_800_year_metrics.csv')
for regime,label in [('historical','未增强 seed7'),('augmented','增强 seed7')]:
 q=annual[(annual.site=='FQ')&(annual.seed==7)&(annual.regime==regime)].sort_values('year')
 d.add_series(label,q.grain_yield_kg_ha.tolist())
replace_chart(s.shapes[2].chart,d);s.shapes[2].chart.value_axis.minimum_scale=0;s.shapes[2].chart.value_axis.maximum_scale=None;s.shapes[2].chart.value_axis.major_unit=None
edits(s,{0:'FQ seed7 已补跑：未增强仍未通过操作门槛',1:'seed7 十年产量：两组均使用修正后的 2018 天气（kg/ha）',4:'未增强 seed7',5:'均产 8175 kg/ha\n灌溉 190.5 mm\n施氮 240 kg/ha',6:'操作复核（修订天气）',7:'小灌占比约 90%\n超过 2/3 上限',8:'已完成 100K 与验证。\n“完成训练”不等于\n“通过管理门槛”。',9:'原冻结口径：10.5 次灌溉/年，小灌 90.48%；修订后仍因小灌过频而不通过。'})
diag=pd.read_csv(OUT/'fq_corrected_operations_diagnostic.csv');r=diag[(diag.regime=='historical')&(diag.seed==7)].iloc[0]
text(s,7,f'{r.irrigation_events_per_year:.1f} 次灌溉/年\n小灌 {r.small_15mm_fraction:.2%}')
note(s,'FQ历史seed7原始漏项已补齐，原4checkpoint与10年验证、23独立PNG已保存。此页用2V02端点。纠正后的操作统计由旧9年事件+修正2018逐日实际I/N构成，见fq_corrected_operations_diagnostic.csv。负向操作判断不依赖尚待回放的AUTO_N产量。')
# Duplicated overview (12) -> cohort changes table.
s=p.slides[11]
edits(s,{0:'2V02：五站八种子均值的增强前后变化',4:'Δ产量（kg/ha）',6:'Δ灌溉／氮',8:'效率与解释'})
for row,site in enumerate(['SY','LC','YC','HL','FQ']):
 r=cohort.loc[site];base=10+row*8
 edits(s,{base:site,base+2:f'{r.delta_grain_yield_kg_ha:+.0f}',base+4:f'{r.delta_total_irrigation_mm:+.1f} / {r.delta_total_n_kg_ha:+.1f}',base+6:(f'WP_ET {r.delta_WP_ET_kg_m3:+.3f}；PFP_N {r.delta_PFP_N:+.2f}' if site!='FQ' else f'WP_ET {r.delta_WP_ET_kg_m3:+.3f}；总体投入略增')})
note(s,'Δ=增强−未增强。灌溉mm、N kg/ha、WP_ET kg/m³、PFP_N kg/kg。每组8seed、10年均值。PFP_N只对N>0定义；FQ历史seed5 N=0，不把未定义值当0，也不把不同有效样本的PFP均值差作为同样本收益。SY PFP_N升高伴随跨seed高变异，并非综合效率提升。')
# Duplicated weather layout (13) -> boundaries and audit provenance.
s=p.slides[12]
edits(s,{0:'结果版本与筛选口径：保留可追溯边界',2:'1V01',3:'原始冻结结果：FQ 2018 保留旧天气和零产量；80 套策略按原 PPT 的参照与门槛完整复核，13 套通过。',6:'2V02',7:'展示最新描述统计：FQ 的 16 套策略已修正 2018 端点；YC 的 16 套策略已补齐十年精确 WP_ET。模型与训练历史不变。',9:'待补',10:'FQ 原筛选包含 AUTO+外施氮对照，其修订天气端点尚缺；因此本次不把冻结名单称为“2V02 五情景最终名单”。',11:'附表保留 80 套策略逐项原因、最新均值、FQ 修订操作记录；本次没有新增训练。'})
note(s,'当前Docker Linux引擎不可用，主机可用物理内存约1.7GiB；未启动Docker或新增训练/回放。缺口是原AUTO+external-N对照的2018修正天气回放，并非16个PPO策略或YC WP_ET没完成。旧native AUTO(N=0)不能替代原AUTO+外施氮。')
# Reorder originals and duplicates without recreating any visual element.
order=[0,1,2,8,9,3,4,5,10,6,11,7,12]
ids=list(p.slides._sldIdLst)
for x in ids:p.slides._sldIdLst.remove(x)
for idx in order:p.slides._sldIdLst.append(ids[idx])
dest=ROOT/'docs/组会-6-1012_结果补全_20261016.pptx';p.save(dest)
# Geometry/template QA against each respective source slide.
mapping=[0,1,2,3,3,3,4,5,5,6,0,7,1]
qa=[]
for i,ref in enumerate(mapping):
 a,b=p.slides[i],source.slides[ref]
 assert len(a.shapes)==len(b.shapes),(i,'shape count')
 for aa,bb in zip(a.shapes,b.shapes):
  assert (aa.left,aa.top,aa.width,aa.height)==(bb.left,bb.top,bb.width,bb.height),(i,'geometry')
 qa.append(dict(slide=i+1,source_slide=ref+1,shapes=len(a.shapes),geometry_preserved=True,editable_charts=sum(x.has_chart for x in a.shapes)))
assert p.slide_width==source.slide_width and p.slide_height==source.slide_height
manifest={'pptx':str(dest.relative_to(ROOT)),'slides':13,'geometry_qa':qa,'original_sha256':hashlib.sha256((ROOT/'references/组会-6-1012.pptx').read_bytes()).hexdigest(),'output_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'visual_qa':'pending PowerPoint render'}
(OUT/'ppt_qa.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print(dest)
