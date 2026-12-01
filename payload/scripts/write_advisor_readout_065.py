"""Package the already computed audit as a Chinese numbered evidence readout."""
from pathlib import Path
import json,hashlib
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'results/advisor_evidence_065_20261018_attempt02'
D=pd.read_csv(P/'joint_80_2V02.csv');T=pd.read_csv(P/'top_yield_seed_per_cohort_descriptive.csv')
E=pd.read_csv(P/'weather_route_effects_seed_bootstrap.csv');S=pd.read_csv(P/'cohort_descriptive_statistics.csv')
B=pd.read_csv(P/'baseline_15_site_scenarios.csv');B.scenario=B.scenario.fillna('null')
C=pd.read_csv(P/'cohort_counts.csv');L=pd.read_csv(P/'leave_one_year_weather_effects.csv')
ORDER=['SY','LC','YC','HL','FQ']
def table(d):
 def fmt(x):
  if pd.isna(x):return '未定义'
  if isinstance(x,float):return f'{x:.2f}'
  return str(x)
 return '| '+' | '.join(d.columns)+' |\n|'+'|'.join(['---']*len(d.columns))+'|\n'+'\n'.join('| '+' | '.join(fmt(x) for x in row)+' |' for row in d.itertuples(index=False,name=None))
def pic(name):return f'![{name}](figures/{name}.png)'

e=[]
for site in ORDER:
 q=E[E.site.eq(site)].set_index('metric');y=q.loc['grain_yield_kg_ha']
 e.append({'站点':site,'未增强均产':y.historical_mean,'增强均产':y.augmented_mean,'产量差kg/ha':y.delta,'差值区间':f'[{y.ci_low:.1f}, {y.ci_high:.1f}]','灌溉差mm':q.loc['total_irrigation_mm','delta'],'施氮差kg/ha':q.loc['total_n_kg_ha','delta']})
t=T[['site','regime','seed','delta_grain_yield_kg_ha','total_irrigation_mm','total_n_kg_ha','irrigation_events_per_year','small_15mm_fraction','distinct_action_schedules']].copy()
t.regime=t.regime.replace({'historical':'未增强','augmented':'增强'});t.small_15mm_fraction*=100
t.columns=['站点','路线','seed','比专家增产kg/ha','灌溉mm','施氮kg/ha','灌溉次/年','小灌占比%','完整动作序列数']
base=[]
for site in ORDER:
 q=B[B.site.eq(site)].set_index('scenario');base.append({'站点':site,'Null产量':q.loc['null','grain_yield_kg_ha'],'记录模板产量':q.loc['recorded_farmer_template','grain_yield_kg_ha'],'专家产量':q.loc['official_extension_expert','grain_yield_kg_ha'],'高于专家策略数/16':f'{int(D[D.site.eq(site)].above_expert_yield.sum())}/16','高于最高主对照策略数/16':f'{int(D[D.site.eq(site)].grain_yield_kg_ha.gt(q.grain_yield_kg_ha.max()).sum())}/16'})
beh=C[['site','regime','small_share_gt_2_3','frequency_gt_1p5','fixed_sequences']].copy();beh.regime=beh.regime.replace({'historical':'未增强','augmented':'增强'});beh.columns=['站点','路线','小灌占比>2/3个数/8','次数>专家1.5倍个数/8','固定十年操作个数/8']
stats=S[['site','regime','grain_yield_kg_ha_mean','grain_yield_kg_ha_sd','grain_yield_kg_ha_min','grain_yield_kg_ha_max']].copy();stats.regime=stats.regime.replace({'historical':'未增强','augmented':'增强'});stats.columns=['站点','路线','均产kg/ha','seed间SD','最低seed均产','最高seed均产']
loo=L.groupby('site').yield_difference_kg_ha.agg(['min','max']).reindex(ORDER).reset_index();loo.columns=['站点','逐年留一后最小差值','逐年留一后最大差值']

report=f'''# 五站 PPO 第一轮证据分析与汇报结论

日期：2026年10月18日。主分析统一使用2V02：五站、两路线、每组8seed、固定100K checkpoint、2014—2023十年验证，共80策略和800年度端点。仅分析现有输出，无新增训练、DSSAT回放或参数调整。

## 先给导师的三个主要结论

**1．产量领先不等于管理证据充分。** 每个站点、每条路线按十年均产最高取1个seed，共10个“产量冠军”，其中7个小灌事件占比超过2/3、6个灌溉频率超过专家1.5倍；两者重叠，不能相加。35个均产高于专家的策略中，24个至少具有小灌比例超参考线、频率超参考线或固定序列之一。这里证明的是评价维度不一致，不是证明这些策略田间不可行。

**2．收益具有明显站点与seed依赖。** 80个策略中35个十年均产数值高于专家，但只有14个增幅超过1%。LC有13/16高于专家，其中12/16还高于本站产量最高的主对照。YC仅2/16数值略高于专家，最大优势只有2.29kg/ha，不能称实质增产。1%仅用于展示效应幅度，不是新设成功门槛。

**3．天气增强尚未显示一致收益，当前不能确认其增益或损害方向。** 四站增强组均产降低，FQ小幅提高；五站产量差的条件性seed-bootstrap区间均包含零。逐年留一后，四负一正的描述方向保持，但这不消除seed不确定性和合同审计限制。

建议目前贡献写成：**利用完整多seed结果和同版本事件重建，量化所测试PPO体系的站点适用性及管理权衡，并直接展示产量优先展示会遗漏的操作特征；天气增强作为辅助的稳健性措施检验。** 不称新PPO理论、通用失败机制或可部署系统。

## 1 数字与图表证明产量优先展示会遗漏什么

取各组十年均产最高seed只用于检查“若只按产量展示，会展示谁”，不是推荐名单。所有候选均为事后描述性选择，没有再次挑选最好年份。

{table(t)}

最直观的例子：

- SY未增强seed1：比专家增产148.4kg/ha，灌溉207mm、施氮200kg/ha，均低于专家266mm和297kg/ha；但每季11.8次灌溉、小灌占91.5%。这是生产/投入优势与操作负担并存，而不是“全面失败”。
- YC两条路线的产量冠军：比专家只多1.44和2.29kg/ha，却均有12.3次灌溉/年、小灌91.9%、灌溉214.5mm对专家211mm。微小均产优势不足以证明优越，尤其不能视为显著增产。
- HL增强seed2：比专家增产36.6kg/ha，小灌92.9%，十年完整动作序列相同。可以是一个有产量表现的静态模板，但不能据此声称动态天气适应。
- LC未增强seed3：比专家增产1244.7kg/ha，灌溉204mm对专家199mm、施氮240对245kg/ha。相对于产量更高的记录模板（8328.2kg/ha、灌溉130mm、施氮250kg/ha），增产867.9kg/ha同时增加74mm灌溉。换基线会改变管理解释，不能只挑最有利对照。

{pic('fig4_yield_only_top_candidates')}

**结论1：已有直接的逐策略证据，表明产量、节资和操作特征并非同一件事。** 不能把7/10称田间失败率；小灌阈值和频率阈值仍是历史探索性参考，且最优seed间可存在数值近似并列。

## 2 产量优势集中在哪里 是否被seed选择夸大

所有产量均为DSSAT模拟kg/ha；每站两个队列共16seed。主对照只指当前同版本Null、记录模板和专家，不包括尚未闭合的AUTO+external N。

{table(pd.DataFrame(base))}

{table(stats)}

{pic('fig1_all_seed_yield_vs_expert')}

图1每个点为一个seed十年均产相对本站专家的百分比；黑线是均值±seed间样本SD，不是置信区间。没有把800条年度记录当800次独立训练。

**结论2：LC提供较明确的产量潜力，其他站点的最好seed往往只是接近专家；同组低产seed仍必须报告。** YC增强组范围3552.3—8202.9kg/ha，且seed SD为1559.7kg/ha；FQ增强组SD为134.5kg/ha。不能说所有站点都同样不稳定，或增强必然增大波动。

## 3 天气增强比较及不确定性

差值=增强−未增强；单位为kg/ha、mm和kg N/ha。区间是以seed为重采样单位、每组独立重采样20000次的百分位95%区间。验证年份固定，不做年行独立抽样、不外推到未来天气或中国全部站点；n=8且合同尚有部分待核实，因此为探索性条件区间。

{table(pd.DataFrame(e))}

{pic('fig2_route_differences_intervals')}

四站点估计为负，FQ约+60.7kg/ha且投入略增。产量区间全部跨零，所以不说“显著减产”“增强无效”或“证明等效”。LC施氮增加46.5kg/ha也是点估计，不能单独当作确定效应。图中WP_ET等其他指标区间需分别读，不把产量的跨零结论套用于所有指标。

每次排除一个验证年，再以剩余九年重算队列均产差：

{table(loo)}

FQ排除2018后仍为正（具体见逐年留一CSV），但这只说明均值方向不由一个年份单独驱动，不证明因果效应。这里没有用不显著来断言零效应。

**结论3：增强路线可以作为训练方法的条件性对照，但不宜成为“已证实改善/损害泛化”的主张。** 目前更强的主线是策略评价；天气增强为辅助实验。

## 4 同版本行为重建及数字修正

本次从原事件/逐日动作记录重建80策略，并用修正版替换16个FQ策略的2018事件。每个策略每年的事件累计灌溉与施氮和2V02端点逐一核对，共800行，最大差值均为0。

{table(beh)}

- 小灌占比>2/3：29/80，其中未增强12/40、增强17/40。
- 灌溉频率>本站专家1.5倍：23/80，其中专家事件数按对应来源核对；FQ修订专家为5.6次/年，YC为5.4次/年。
- 十年完整动作序列唯一：30/80，其中未增强10/40、增强20/40。旧1V01为34/80，四个FQ未增强策略在修订2018后从1种变为2种序列，因此这里必须用30，不可继续引用34。
- 三项任一标记：55/80，标记重叠，不是可部署性判决。均产高于专家的35个策略中，22个小灌超参考线、4个固定操作，合并任一三项标记为24个。
- 跨年完整序列出现2种不等于“学到了天气响应”。FQ2018输入修正造成的变化可能通过作物状态、允许动作或终季长度形成，需要保持这个解释边界。

{pic('fig3_yield_behavior_joint')}

**结论4：静态操作和小剂量操作是需要独立报告的属性，不能由产量或动作序列计数直接推出适应能力或农学失败。** 本次贡献是把这些属性与同一策略的收益对齐，而不是为它们预设因果机制。

## 5 阈值敏感性而非新成功率

原233筛选包含事后门槛、YC例外和既有候选锚点；13/80仍只作为旧冻结口径的探索记录，不在本轮冒充2V02最终名单。

为展示规则依赖，本轮额外做一张**新的说明性扫描**：固定“均产>专家、灌溉和施氮均不高于专家、完整年序列≥2”，不设站点豁免或候选锚点；小灌上限从0扫到1，频率上限从专家1倍扫到2倍。231个组合中计数为2—14。它不是原233复算，不是选最佳阈值，也不是部署成功率。

{pic('fig5_threshold_sensitivity')}

**结论5：必须报告连续指标和规则，不能用一个通过比例代替策略价值。** 本轮不把任意综合权重变成“行为校正总分”，也不为了保留候选而调阈值。

## 6 可比性与模拟校验的实际审计进展

### 已核实

- 800条年度记录无策略—年份重复或缺失；80个seed均值从年度表重算后与归档均值一致。
- 五站16个面板的三个主基线逐年产量、灌溉、施氮完全一致，去重后150条基线年度记录。不存在同一站点换seed就换专家端点的问题。
- 80个模型索引均为100K；80份归档配置文件的PPO超参数和16动作网格均与canonical记录匹配。
- YC所有8组增强/未增强有效配置，算法超参数、动作、约束、归一化、奖励、checkpoint列表和请求步数共56项比较相同。这比笼统声称“无法比较”更具体。
- PFP_N零施氮年度保持未定义。本轮不把FQ两组不同有效样本数的PFP_N差解释成同样本效应；WP_ET来自2V02已归档精确ETCP回放记录。

### 尚未闭合 不能夸大为已通过

- 非YC路线的部分配置是base YAML，文件中仍写5000步和I160，实际有训练wrapper修改为正式步数、预算和胁迫惩罚。已定位040_28/040_36的运行时覆盖来源，但本轮没有认证所有80模型的有效奖励/约束、初始化及二进制输入哈希完全一致。不能把base YAML不同或陈旧值直接叫真实训练混杂，也不能据此宣布只改了天气。
- 天气路线来源不同：SY/LC为059外部天气增强，HL为GPCC_RAW拟合WGEN，FQ为多年份WGEN，YC为004_03/004_05 WGEN。YC原实际逐日训练天气归档不完整；HL有native FIELD及补缺情景限制。跨站不能假定同一个增强处理。
- **查到了已有HLA校准材料，不是“完全没有校验”。** 其中2007/2009候选对照CSV记录产量观测7420/8835、模拟7986/8695kg/ha；另一选择说明列出的当时基线参数和结果不同。这说明有历史校准/候选比较，但尚需把实际80模型所用的品种、土壤、初始条件与该校验文件绑定，不能把候选拟合精度自动当作当前五站独立校验精度。
- 也找到实测物候日期表和初始土壤水氮处理说明；后者包含估计补缺值及不同历史profile，需核对当前运行版本。不声称全部初始条件均为实测。
- 当前FQ Null均产7567.6kg/ha，约为专家8140.1kg/ha的93.0%。Null是无新增灌溉/施氮，不是土壤无氮；背景生产能力高会影响节资与PFP_N解释，不能直接称低投入策略学到了高效氮管理。
- FQ修订AUTO+external N对照仍未闭合，不以原生AUTO、N=0代替，不据此新增五情景通过名单。

详见合同矩阵、80配置审计表及56项YC有效配置比较。以上是第一轮审计范围，不是对所有历史资料不存在与否的穷尽判断。

## 7 下次汇报如何讲贡献

**贡献1 候选评价的直接证据。** 从全部80策略中按统一规则取出10个产量冠军，发现7个高小灌占比、6个高操作频率；说明“产量领先”无法替代操作审计。贡献限定为本实验的量化证据，不宣称首次发现seed随机性。

**贡献2 站点适用性及收益幅度。** 完整队列显示LC有较明确的产量潜力，而YC最好优势仅约2kg/ha；将“哪里有收益、收益多大、伴随什么投入”分开陈述，比单个冠军案例更可信。

**贡献3 训练天气路线的条件性检验。** 固定历史年份下四站均产差为负、一站小幅正，产量差区间均跨零。支持“未显示一致收益”，不支持“增强一定无效”，提供何种额外证据仍需补齐的边界。

可直接汇报的一段话：

> 我们用同版本80个策略、800个验证年端点重新对齐了产量、投入和事件记录。结果显示，如果每组只展示最高产seed，10个冠军中7个小灌占比超过原参考线；因此高产展示不能证明操作合理性。收益也有站点差异，LC存在较明确的产量潜力，而YC冠军相对专家只多约2kg/ha。天气增强四站均产下降、一站小幅提高，但seed不确定区间均跨零，目前只能说未显示一致收益。我们的贡献应是量化策略可靠性与评价盲区，而不是宣称已建立自主选最优策略的大田系统。

## 8 交付物与复核方式

- 本报告：编号结论、数字、五张图和贡献表述。
- 数字与图表PDF：五页可直接展示的英文图表；PNG和可编辑SVG在figures目录。
- joint_80_2V02.csv：同版本联合主表；annual_800_with_expert.csv：逐年端点及专家差值。
- top_yield_seed_per_cohort_descriptive.csv：10个冠军及管理特征；operations_80_2V02.csv和operations_800_2V02.csv：行为指标。
- weather_route_effects_seed_bootstrap.csv：所有差值及条件区间；leave_one_year_weather_effects.csv：留一年敏感性。
- contract_matrix_first_pass.csv、config_file_audit_80.csv、yc_effective_contract_comparison_56.csv：配置审计范围。
- quality_checks.json、source_sha256.json：质量门槛与本轮实际读取文件的哈希。

方法脚本为scripts/analyze_advisor_evidence_065.py；报告脚本为scripts/write_advisor_readout_065.py。输出存在时分析脚本拒绝覆盖。首次中间目录保留，其专家频率有待补齐，不作为本报告输入；本报告以attempt02目录为准。脚本及旧结果均未被训练或回放改写。
'''
out=P/'第一轮分析_编号结论与贡献.md'
if out.exists():raise FileExistsError(out)
out.write_text(report,encoding='utf-8')

# A short readout for copying into a slide, separate from the detailed evidence record.
short='''# 导师汇报一页结论

1. **高产不能替代管理审计。** 10个队列产量冠军中，7个小灌比例>2/3，6个灌溉频率>专家1.5倍；阈值为探索性参考，不等于田间失败判决。
2. **优势依赖站点与seed。** 35/80策略均产数值高于专家，14/80增幅>1%；LC13/16高于专家，而YC最好只高2.29kg/ha。1%不是成功门槛，微小优势不称实质增产。
3. **天气增强未显示一致收益。** SY/LC/YC/HL均产差为−482/−329/−247/−324kg/ha，FQ约+61；五站产量差seed-bootstrap区间均跨零，不能称增强无效或显著减产。
4. **同版本重算修正旧结论。** 2V02固定十年操作为30/80，不再是旧34/80；小灌比例>2/3为29/80。事件累计水氮与800个年度端点全部吻合。
5. **贡献与边界。** 贡献是所测试PPO体系的收益分布、管理权衡及评价盲区的量化；非自主选最优策略、田间部署、通用机制证明。已核对基线和超参数，但非YC有效约束全链路及校验—当前模型关联仍需补齐。

推荐顺序：图4冠军表 → 图1全部seed → 图2增强差值及区间 → 图3行为联合图；图5阈值扫描作为问答备用。
'''
(P/'导师汇报_一页结论.md').write_text(short,encoding='utf-8')

calpath=ROOT/'DSSAT_auto_validation/HLA_2004/cultivar_calibration_HLA2004_480/figures/hla_2007_cal_2009_val_observed_vs_simulated.csv'
cal=pd.read_csv(calpath);cal['yield_error_kg_ha']=cal.sim_hwam-cal.obs_hwam;cal['yield_error_pct']=100*cal.yield_error_kg_ha/cal.obs_hwam
cal.to_csv(P/'historical_HLA_calibration_candidate_inventory.csv',index=False,encoding='utf-8-sig')
(P/'calibration_inventory.md').write_text('已找到HLA 2007/2009校准/验证候选CSV及选择说明、实测物候表和初始条件说明。候选参数与选择说明当时基线不同，未认证为当前80策略使用的参数。该CSV只作资料盘点，不能作为当前五站定量校验结论。\n',encoding='utf-8')
(P/'visual_qa.md').write_text('2026-10-18：五张PNG逐张查看；坐标、单位、图例、10冠军表与CSV核对；无截字或重叠。PDF含五张相同matplotlib图，无额外重新绘图。图为汇报尺寸，不宣称已满足某期刊最终版式。首次中间输出中的YC专家频率缺失，已在attempt02补齐并加非空断言；FQ频率参照更新为修订事件5.6次/年。\n',encoding='utf-8')
print(out)
