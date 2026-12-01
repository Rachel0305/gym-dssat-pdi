"""Organize existing evidence only. No model loading, training or simulation."""
from pathlib import Path
import hashlib
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/paper_synthesis_068_20261020'
OUT.mkdir(exist_ok=False)
sources = {
    'policies': 'results/benefit_reliability_066_20261019/primary_policy_table_80.csv',
    'repeat': 'results/conclusion_reconciliation_067_20261019/seed_repeatability_existing_rules.csv',
    'funnel': 'results/conclusion_reconciliation_067_20261019/yield_only_start_descriptive_funnel.csv',
    'weather': 'results/advisor_evidence_065_20261018_attempt02/weather_route_effects_seed_bootstrap.csv',
    'welch': 'results/benefit_reliability_066_20261019/weather_yield_Welch_vs_bootstrap.csv',
}
data = {k: pd.read_csv(ROOT / v) for k, v in sources.items()}
p, r, f, w, ci = (data[k] for k in ['policies', 'repeat', 'funnel', 'weather', 'welch'])
r = r[r.reference_kind.eq('primary')]
assert len(p) == 80 and len(r) == 10
assert f.N1_yield_ge_95pct.sum() == 51
assert f.N2_neither_input_increased.sum() == 31
assert f.N3_no_small_or_frequency_flag.sum() == 19
assert p.yield_gain.sum() == 13 and p.yield_preserving_saving.sum() == 31
assert p.benefit_union.sum() == 43

def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'] + ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])

rows, repeat_rows, weather_rows = [], [], []
for site in ['SY', 'LC', 'YC', 'HL', 'FQ']:
    q = p[p.site.eq(site)]
    rr = r[r.site.eq(site)].set_index('regime')
    ww = w[w.site.eq(site)].set_index('metric')
    cc = ci[ci.site.eq(site)].iloc[0]
    ff = f[f.site.eq(site)].iloc[0]
    rows.append(dict(site=site, reference=q.reference_scenario.iloc[0], yield_gain_count=int(q.yield_gain.sum()), saving_count=int(q.yield_preserving_saving.sum()), historical_benefit_count=int(rr.loc['historical', 'benefit_count']), augmented_benefit_count=int(rr.loc['augmented', 'benefit_count']), N1=int(ff.N1_yield_ge_95pct), N2=int(ff.N2_neither_input_increased), N3=int(ff.N3_no_small_or_frequency_flag), fixed_among_N3=int(ff.fixed_sequences_among_N3), weather_yield_delta=float(cc.difference), weather_I_delta=float(ww.loc['total_irrigation_mm','delta']), weather_N_delta=float(ww.loc['total_n_kg_ha','delta']), weather_yield_welch_low=float(cc.welch_low), weather_yield_welch_high=float(cc.welch_high)))
    repeat_rows.append([site] + [f"{int(rr.loc[t,'benefit_count'])}/8（{100*rr.loc[t,'wilson_low']:.1f}–{100*rr.loc[t,'wilson_high']:.1f}%）" for t in ['historical','augmented']] + [f"{rr.loc['historical','best_minus_median_kg_ha']:.1f} / {rr.loc['augmented','best_minus_median_kg_ha']:.1f}"])
    weather_rows.append([site, f'{cc.difference:+.1f}', f"{ww.loc['total_irrigation_mm','delta']:+.1f}", f"{ww.loc['total_n_kg_ha','delta']:+.1f}", f'[{cc.welch_low:.1f}, {cc.welch_high:.1f}]'])
pd.DataFrame(rows).to_csv(OUT / '主要结果数字汇总.csv', index=False, encoding='utf-8-sig')
repeat_table = table(['站点','历史天气：收益重复数及95%区间','增强天气：收益重复数及95%区间','最好产量减组内中位数：历史/增强（kg/ha）'], repeat_rows)
weather_table = table(['站点','产量差（kg/ha）','灌溉差（mm）','施氮差（kg N/ha）','产量差Welch 95%区间'], weather_rows)
funnel_table = table(['站点','仅产量条件 N1','加投入条件 N2','加小灌/频率参考 N3','N3内固定日程数'], [[x.site,x.N1_yield_ge_95pct,x.N2_neither_input_increased,x.N3_no_small_or_frequency_flag,x.fixed_sequences_among_N3] for x in f.itertuples()] + [['合计',51,31,19,7]])
tasks = [
 ('P0-1','闭合五站训练与评价可比性','配置、运行时覆盖、日志、manifest、实际输入哈希','逐站列明奖励、动作、约束、初始条件、步数、天气来源和实际使用范围；每项标已证实/待核实/无法追溯；优先非YC四站','否','只读归档；不构造训练环境'),
 ('P0-2','绑定校验材料与当前模型输入','品种、土壤、初始条件、观测与模拟校验文件','五站逐项关联实际输入；历史HLA候选校验与当前配置一致性单列；缺失就明确限制，不以候选精度代替当前模型精度','否','只整理既有证据'),
 ('P1-1','更新正文图表与口径','065/066/067现有表','统一主参照和阈值；重画含固定日程排除列的旧图；正文数字逐项回到源表；保留旧文件','否','小型CSV与绘图'),
 ('P1-2','审计天气增强实际训练分布与训练过程','实际天气清单、日志、既存学习曲线与checkpoint元数据','分站对比训练/验证生育期天气分布与实际覆盖；核查预算及轨迹；区分观察和机制假说；缺归档不能用计划场景代替','否','先清单与日志；不加载80模型到内存'),
 ('P1-3','核清自适应规则基线缺口','AUTO+external N及FQ2018修订记录','列出可比端点与缺失端点；禁止用自动灌溉但无外部施氮的方案冒充同一基线','否','本阶段只查已有结果'),
 ('P2-1','按证据缺口决定最小补充回放','P0/P1审计结果','先写具体问题、固定策略、天气、指标与停止条件，再决定是否补规则基线或冻结策略回放；先smoke','不重训；必要时少量模拟','本次不启动；不自动扩种子/站点'),
 ('P2-2','起草结果与讨论','统一后的主表、图和证据边界','结果按四条结论；讨论回答增强假设与观测的差距、重复收益及操作权衡；未知机制不写成发现','否','可与证据整理并行'),
]
pd.DataFrame(tasks, columns=['优先级','任务','证据输入','验收标准','新增训练','算力与边界']).to_csv(OUT/'下一步任务清单.csv',index=False,encoding='utf-8-sig')
report = f'''# 论文结果、结论与下一步任务：统一版

日期：2026-10-20。整理既有2V02及065—067分析；本轮无新增训练、模拟或阈值调优。后文“历史/增强”指两条训练路线，均在历史验证天气上评价。

## 一、论文要回答什么

**在DSSAT模拟中，所测试的PPO水氮管理体系能在什么站点获得什么收益，这些收益在重复训练中出现多少次，又伴随什么投入、操作特征与年度风险？**

主线为“收益—训练重复性—管理权衡”。天气增强是辅助问题：扩展训练天气是否改善上述表现。论文的贡献是现有体系的系统计算评估，不预设必须证明全部站点成功，也不将结果归为PPO普遍失败。

这次补入的两点：

1. **天气增强有合理的改善预期，但收益需要验证。** 扩展训练天气与提高固定预算下的验证表现之间不存在本研究已证明的必然关系。比较的意义是检查这项措施是否改善产量、投入与收益重复比例；本历史窗口不能覆盖所有未来极端天气或分布外泛化。
2. **将“碰运气”的叙述改为“训练所得策略的收益重复性”。** seed是训练随机过程的控制参数，不是给策略评分的输入。训练重复会产生不同策略；应报告整组表现、满足条件的比例和最好结果的代表性。更准确的措辞不能代替改进：目前没有证据证明已降低训练差异或提高好结果比例。

## 二、统一比较口径

五站×两路线×8次训练，共80个策略，固定100K checkpoint，2014—2023年共800个策略年度端点。主要分析单位为站点—路线—seed的十年均值，年度数据是策略内重复测量，不当作800个独立训练样本。

主参照取每站专家与记录模板中十年均产更高的**实际方案**：LC为记录模板，其他四站为专家。投入使用同一方案自身的水氮量；另外保留分别相对专家和模板的结果。操作频率以专家为独立参考，需在图注中说明。

两类收益分开呈现：①十年均产较主参照增加至少1%；②均产损失不超过5%，两项投入均不增加，且至少一项节省10%。第二类称“损失≤5%的节资”，不能笼统称为已证明保产。两类可重叠，其并集仅用于重复数统计。

1%、5%、10%、小灌≤15mm且占比>2/3、频率>专家1.5倍均为看过数据后的探索性参考。066固定规则与067解释修订分别保留，不能称预注册。固定日程只作标签，不自动排除。所有收益均为模拟收益，不是田间成功率。

## 三、四条可以汇报的结果与结论

### 1. 收益类型因站点而异：LC增产伴随追加灌溉，其他站点主要出现节资收益

相对较强的实际主参照，13/80策略达到≥1%增产，其中LC占12个，SY占1个。LC这12个策略增产101.1—867.9kg/ha（中位377.4），追加灌溉35.0—78.5mm（中位69.5），施氮减少10—170kg N/ha（中位减少10）。**应说追加灌溉下的增产权衡，不能说水氮同时增加。**

另有31/80达到“损失≤5%的节资”：SY 10、HL 10、FQ 10、YC 1、LC 0。其中20/31产量损失≤1%，15/31产量不低于参照；因此也不能把31个都概括为减产换节资。增产型与节资型重叠1个，并集为43个。

**结论：所测试体系获得的收益具有站点差异，不能用一个最高产案例代表五站，也不能把产量与水氮收益合成单一成功判断。**

### 2. 部分收益可重复获得，但出现比例依赖站点与训练路线

{repeat_table}

区间为n=8训练重复的Wilson 95%区间，是固定历史窗口和当前配置下的探索性比例描述；不是新设备、新天气或田间应用的成功概率。每个模型文件哈希均不同；部分策略在已测试天气上的动作相同，不等于模型相同，也不能据此直接把8次独立训练改成更小样本数。

LC两路线均为6/8；YC为0/8与1/8，说明站点之间的收益重复性差异不能靠展示冠军解决。YC最好产量与组中位数相差约1640—1651kg/ha，表明其最好结果尤其缺乏整组代表性。

**结论：已有重复出现的模拟收益，但尚未达到跨五站、跨训练重复稳定获得收益的水平。这里评价的是训练流程的重复表现，不是随机生成管理方案。**

### 3. 加入投入与操作信息会改变评价；十年均值还会掩盖年度差异

真正从产量条件开始的描述性漏斗如下。N1为均产≥主参照95%；N2再要求两投入均不增加；N3再要求未超过小灌占比与灌溉频率参考线。

{funnel_table}

51→31→19分别展示投入和操作条件如何改变集合。其中19个仍有7个固定日程，全部保留并标注；19不是推荐名单或大田成功数。旧43→31→12的起点已含投入条件，不能作为“仅看产量”的漏斗，旧12也不能继续当最终筛选结论。

全体80策略中29个小灌占比超参考线，23个频率超参考线，30个十年操作完全固定。小灌、高频和固定日程是不同属性；未经机制或农学验证，不直接称失败。固定日程不能证明天气反馈能力，也可能是一种有价值的静态方案。

年度例子：FQ历史路线seed2/3/4/6十年均产约低2.38%—3.49%，但最差年低10.57%—11.17%，均发生在修订输入后的2018年，应明确这一输入依赖。HL历史seed6十年均产约高0.42%，节水39.5mm、减氮57kg/ha；虽然10年数值均高于专家，每年只高0.75—60.65kg/ha，且9/10年日程相同。它是探索性节资案例，不能包装成显著增产或动态适应能力证据。

**结论：需要联合报告产量、投入、操作特征和年度风险；只报十年最高产不能完整评价管理收益。**

### 4. 天气增强未一致改善产量或收益重复比例，当前不能宣称已提升训练可靠性

以下均为增强减历史路线的组均值差；产量区间以训练seed为样本计算Welch区间，作为既有bootstrap的补充。

{weather_table}

五站中四站产量点估计为负、FQ为正；收益重复数分别为SY 6→4、LC 6→6、YC 0→1、HL 6→4、FQ 5→5。水氮变化方向也不一致。五站产量差区间均跨零，不能说证明无效、等效或显著减产，也不能排除有实际意义的正负变化。

五站天气增强来源不同，且非YC运行时合同仍未完全闭合，因此这是**五个站点各自路线的条件性对照**，不能合并成一个统一增强处理的因果效应。

**结论：在当前各站训练路线、固定100K检查点及历史验证窗口下，未观察到天气增强带来一致的产量收益或收益重复比例提升。**

## 四、如何回应导师补充的两点

**天气增强为什么没有按预期提升？** 论文必须回答“观察到什么、能判断到哪一步”，但目前不必硬给一个原因。可检验的解释包括增强天气与验证目标的匹配、固定步数下的实际天气覆盖、训练过程是否充分以及路线的配置差异；这些均先列假说，需审计后才判断。当前不能直接写“增强使学习更困难”“PPO不利用天气”或“预算不足导致失败”。

通用领域随机化研究也报告过采样方式与跨领域优化的限制，说明增加场景并非无需条件的改善保证；这些仅是背景，不是本作物实验的机制证据：[Mehta等，2020](https://proceedings.mlr.press/v100/mehta20a.html)、[Zhao与Hospedales，2021](https://proceedings.mlr.press/v157/zhao21b.html)。

**如何讲训练重复差异？** 正文使用“独立重复训练所得策略”“收益重复比例”“最好结果与整组表现的差距”。完整报告n=8和区间，不用“随机撞到好策略”，也不用“消除了随机性”“已实现稳定优化”。若后续目标是提高好结果比例，需要额外、受控的改进实验；本轮评估没有实现这一目标，不能用措辞代替实验。

## 五、论文结构与图表

Results与Discussion分开。Results依次写：3.1站点收益与投入权衡；3.2训练重复性；3.3操作特征与年度风险；3.4天气增强辅助对照。Discussion解释这些观察对评价PPO水氮策略的意义、增强假设的边界及证据缺口。

建议主图：图1五站分布及数据划分；图2全部seed相对主参照的产量—灌溉—施氮分布；图3各路线收益重复数、区间与最好/中位表现；图4投入及操作信息引起的集合变化，附年度风险或代表过程；图5天气增强逐站差值及区间。逐日过程图与完整逐年结果、阈值扫描放补充材料，正文仅选有明确用途的案例并标为事后选择。

表格保留观测变量、PPO参数、约束，并把原“seed筛选门槛”改为“探索性评价定义与敏感性设置”；补充逐站训练合同矩阵。主表列十个站点—路线的收益、投入及重复比例。

066旧图中含“固定日程排除”或旧12个最终数量的图、表必须更新后再入正文，尤其fig1/fig2/fig5；不覆盖旧文件。过程图不能只选最佳年证明普遍优越。

## 六、贡献如何写

1. 在五站、80个训练策略与统一版本年度/事件结果上，量化所测试体系的站点收益类型及水氮投入权衡。
2. 以训练重复为单位，联合报告收益出现比例、组内差异与年度表现，说明最好产量结果的代表性边界。
3. 量化加入投入与操作信息后评价集合的变化，并将天气增强作为训练措施的逐站条件性检验。

这是经验评估贡献。尚未证明新的PPO理论、通用失败机制、自主选出最优方案、未见站点迁移或田间可部署性。

## 七、下一步任务：先闭合证据，再决定补实验

{table(['优先级','任务','验收标准','算力安排'], [[a,b,d,g] for a,b,c,d,e,g in tasks])}

**立即优先做P0-1与P0-2：训练评价合同、校验—当前输入的关联。** 这是确定论文主张上限的两项工作。随后统一图表，并利用既有天气和训练日志检查增强预期与观测之间的差距。P2任何模拟仅在前面审计明确具体缺口后另立最小方案，本次不启动；不为了得到好结果自动重训、扩种子或修改奖励。

没有找到证据的项目就保持“未闭合”，并据此限制主张。HLA历史候选校准材料存在，不等于五站当前80模型已经完成独立校验；缺少可比自适应规则基线时，只能回答相对已核验基线的表现。

## 八、来源与版本

本文件优先采用067修订的解释口径。066原始固定规则、旧12个条件数及图件作为历史记录保留，不回写。产量/投入/操作使用2V02同版本结果。800年度事件累计水氮与端点已在前轮核对一致；本轮读取汇总表，不重跑模拟。

源文件清单与SHA256见同目录source_sha256.json；可复算脚本为scripts/organize_paper_results_068.py。主要结果数字汇总.csv保存五站核心数值，下一步任务清单.csv保存任务及验收要求。
'''
(OUT/'论文结果结论与下一步任务_20261020.md').write_text(report,encoding='utf-8')
brief = '''# 导师汇报：四条结论与下一步

口径：五站、两训练路线、每路线8次重复，80策略；固定100K检查点，2014—2023年DSSAT模拟。LC与记录模板比，其余站与专家比；阈值为探索性参考。

1. **收益有站点差异，也有投入代价。** 13/80达到≥1%增产，其中LC占12个；LC增产101—868kg/ha，同时灌溉增加35—78.5mm、施氮减少10—170kg N/ha。另31个满足“产量损失≤5%且节资”，其中20个损失≤1%、15个产量不低于参照。
2. **部分收益可以重复获得，尚未跨五站稳定出现。** 历史/增强路线收益重复数：SY 6/8与4/8，LC 6/8与6/8，YC 0/8与1/8，HL 6/8与4/8，FQ 5/8与5/8。YC最好产量比组中位数高约1640—1651kg/ha，不能以冠军代表整组。这里描述训练所得策略的重复表现，不称随机生成方案。
3. **只看产量会遗漏投入和操作信息。** 从均产≥参照95%的51个策略开始，加入水氮不增加条件剩31个，再加入小灌/频率参考剩19个；其中7个固定日程保留并标注。19不是推荐数或田间成功数。十年均值还需结合最差年度表现解释。
4. **天气增强未表现出一致提升。** 组均产差依次为SY −482、LC −329、YC −247、HL −324、FQ +61kg/ha，五站区间均跨零；收益重复数也未一致增加。增强有合理预期，但本实验尚未证明提高可靠性，也未证明增强无效；五站处理不同，只作逐站条件性比较。

**论文目标：评估所测试PPO水氮管理体系的收益重复性及管理权衡。** 贡献来自完整队列和联合评价，不主张新算法理论或大田自主部署。

**下一步：** 先核清非YC训练运行时合同、将历史校验文件绑定当前品种/土壤/初始条件；再更新图表，审计实际增强天气覆盖及已有学习曲线。先用归档证据回答问题，不新增大规模训练。若仍需补模拟，围绕具体缺口制定最小回放方案。
'''
(OUT/'导师汇报_四条结论.md').write_text(brief,encoding='utf-8')
hashes = {v: hashlib.sha256((ROOT/v).read_bytes()).hexdigest() for v in sources.values()}
hashes['scripts/organize_paper_results_068.py'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(OUT/'source_sha256.json').write_text(json.dumps(hashes,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'output':str(OUT),'policies':len(p),'repeatability_cohorts':len(r),'gain':int(p.yield_gain.sum()),'saving':int(p.yield_preserving_saving.sum()),'benefit_union':int(p.benefit_union.sum()),'funnel':[51,31,19]},ensure_ascii=False))
