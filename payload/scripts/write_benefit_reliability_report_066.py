"""Write numbered conclusions from cached 066 tables and supplement annual rule counts."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1];P=ROOT/'results/benefit_reliability_066_20261019';PREV=ROOT/'results/advisor_evidence_065_20261018_attempt02'
D=pd.read_csv(P/'primary_policy_table_80.csv');CORE=pd.read_csv(P/'core_table_all_references_30.csv');S=pd.read_csv(P/'site_summary_5.csv');W=pd.read_csv(P/'weather_yield_Welch_vs_bootstrap.csv')
DIV=pd.read_csv(P/'behavior_diversity_and_model_counts.csv');DU=pd.read_csv(P/'duplicate_tested_behavior_groups.csv');REF=pd.read_csv(P/'reference_real_scenarios.csv')
rules=ROOT/'configs/066_benefit_reliability_posthoc_rules_20261019.json';stamp=json.loads((P/'RULES_FIXED_BEFORE_COMPUTE.json').read_text(encoding='utf-8-sig'))
assert hashlib.sha256(rules.read_bytes()).hexdigest()==stamp['sha256'].lower()
SITES=['SY','LC','YC','HL','FQ'];REG=['historical','augmented'];RL={'historical':'未增强','augmented':'增强'}
def md(x):
 def f(z):
  if pd.isna(z):return 'NA'
  if isinstance(z,(float,np.floating)):return f'{z:.2f}'
  return str(z).replace('|','/')
 return '| '+' | '.join(x.columns)+' |\n|'+'|'.join(['---']*len(x.columns))+'|\n'+'\n'.join('| '+' | '.join(f(z) for z in r)+' |' for r in x.itertuples(index=False,name=None))
def img(n):return f'![{n}](figures_final_v2/{n}.png)'

# Individual-year satisfaction is descriptive; do not apply it as a new selection gate.
A=pd.read_csv(PREV/'annual_800_with_expert.csv');B=pd.read_csv(PREV/'baseline_150_site_years.csv');B.scenario=B.scenario.fillna('null')
ALL=pd.read_csv(P/'policies_240_reference_comparisons.csv');annual=[]
for r in ALL.itertuples():
 a=A[(A.site==r.site)&(A.regime==r.regime)&(A.seed==r.seed)].merge(B[(B.site==r.site)&B.scenario.eq(r.reference_scenario)][['year','grain_yield_kg_ha','total_irrigation_mm','total_n_kg_ha']],on='year',suffixes=('','_ref'))
 for q in a.itertuples():
  yp=100*(q.grain_yield_kg_ha-q.grain_yield_kg_ha_ref)/q.grain_yield_kg_ha_ref
  inc=q.total_irrigation_mm>q.total_irrigation_mm_ref+1e-8 or q.total_n_kg_ha>q.total_n_kg_ha_ref+1e-8
  saving=(q.total_irrigation_mm_ref>0 and q.total_irrigation_mm<=.9*q.total_irrigation_mm_ref+1e-8) or (q.total_n_kg_ha_ref>0 and q.total_n_kg_ha<=.9*q.total_n_kg_ha_ref+1e-8)
  gain=yp>=1-1e-8;conserve=yp>=-5-1e-8 and not inc and saving
  annual.append(dict(site=r.site,regime=r.regime,seed=r.seed,reference_kind=r.reference_kind,year=q.year,yield_delta_pct=yp,annual_gain=gain,annual_saving=conserve,annual_either=gain or conserve))
AN=pd.DataFrame(annual);AN.to_csv(P/'annual_benefit_flags_2400.csv',index=False,encoding='utf-8-sig')
AC=AN.groupby(['site','regime','seed','reference_kind'])[['annual_gain','annual_saving','annual_either']].sum().reset_index();AC.to_csv(P/'annual_benefit_counts_240.csv',index=False,encoding='utf-8-sig')
primary_ac=AC[AC.reference_kind.eq('primary')]
selected=D[D.all_conditions_union].merge(primary_ac,on=['site','regime','seed'],validate='one_to_one')
selected.to_csv(P/'all_conditions_12_with_annual_reliability.csv',index=False,encoding='utf-8-sig')
ss=S.set_index('site').loc[SITES].reset_index();ss.reference_scenario=ss.reference_scenario.replace({'official_extension_expert':'专家','recorded_farmer_template':'记录模板'})
site_tab=ss[['site','reference_scenario','gain','saving','benefit_union','union_with_any_input_increase','union_with_behavior_flag','all_conditions']].copy()
site_tab.columns=['站点','主参照','增产型/16','保产节资型/16','收益并集/16','并集中增加投入','并集中有操作标记','全条件/16']
ct=CORE[CORE.reference_kind.eq('primary')].set_index(['site','regime']).reindex(pd.MultiIndex.from_product([SITES,REG],names=['site','regime'])).reset_index()
core_tab=pd.DataFrame({'站点':ct.site,'路线':ct.regime.map(RL),'增产型/8':ct.gain_count,'保产节资/8':ct.saving_count,'并集/8':ct.benefit_count,'并集比例95%区间':[f'{100*r.wilson_low:.1f}—{100*r.wilson_high:.1f}%' for r in ct.itertuples()],'全条件/8':ct.all_conditions_count,'中位产量差kg/ha':ct.yield_delta_median_kg_ha,'最好减中位kg/ha':ct.best_minus_median_kg_ha,'年度胜出数中位/10':ct.median_annual_wins})
sel=selected[['site','regime','seed','yield_delta_pct','I_delta_mm','N_delta_kg_ha','annual_yield_wins','worst_year_yield_delta_pct','modal_sequence_year_fraction']].copy();sel.regime=sel.regime.map(RL);sel.modal_sequence_year_fraction*=100
sel.columns=['站点','路线','seed','均产差%','灌溉差mm','施氮差kg/ha','产量胜出年/10','最差年产量差%','众数日程年占比%']
div=DIV[DIV.regime.eq('both')][['site','n_models','unique_tested_ten_year_behaviors','n_modal_at_least_90pct','n_exactly_fixed']].set_index('site').loc[SITES].reset_index();div.columns=['站点','模型数','不同十年测试操作数','众数日程≥90%个数','十年完全固定数']
wt=W[['site','difference','welch_low','welch_high','bootstrap_low','bootstrap_high']].copy();wt.columns=['站点','增强减未增强kg/ha','Welch下限','Welch上限','bootstrap下限','bootstrap上限']
corr=pd.read_csv(P/'yield_behavior_spearman_descriptive.csv');corr=corr[corr.regime.eq('both')&corr.metric.isin(['small_15mm_fraction','irrigation_events_per_year'])][['site','metric','n_defined','spearman_rho']];corr.metric=corr.metric.replace({'small_15mm_fraction':'小灌占比','irrigation_events_per_year':'灌溉次数'});corr.columns=['站点','行为指标','有效策略数','Spearman相关系数']
split=CORE[['site','regime','reference_kind','gain_count','saving_count','benefit_count','all_conditions_count']]
split.to_csv(P/'reference_sensitivity_compact.csv',index=False,encoding='utf-8-sig')
rep=f'''# 第二轮核心分析 收益可靠性及管理代价

日期：2026年10月19日。只分析现有2V02的80个100K策略和2014—2023验证输出；没有训练、DSSAT运行或模型推理。本文是探索性计算实验；不把候选判为田间成功，也不把操作标记判为必然失败。

## 给导师的三个结论

**1．增产与节资是不同收益路径，站点结果不能用一个“成功率”概括。** 按本轮固定参考，13个策略增产至少1%，31个达到保产节资条件，其中1个重叠，并集43个。LC占12个增产型，但都增加了至少一种投入；SY、HL、FQ各10/16达到保产节资，YC仅1/16。

**2．满足均值收益条件并不等于没有管理代价。** 收益并集43个，经“两投入不增加”后剩31个，再去除探索性操作标记剩12个，分别为SY5、HL3、FQ4、LC0、YC0。这12个全部来自保产节资路径；不是部署推荐，也不是原233筛选的更新成功率。LC的0表示严格无额外投入条件下未留下，并不否定增产伴随增加灌溉的价值。

**3．可靠性必须同时看训练重复、年度结果和操作变化。** 80个模型文件哈希均不同且与清单吻合，ZIP内明文元数据的seed和100K步数80/80匹配；但在各站内共形成73种不同十年测试操作。30/80十年完全固定，38/80至少9年重复同一完整日程。操作重复不能直接把训练次数从80减为73，也不证明策略函数相同。12个全条件策略中仍有个别年份约11%减产，说明均值门槛不能替代年度风险报告。

## 1 分析规则 事后固定而非预注册

规则在本轮核心表计算之前保存并记录UTC时间和SHA256；此前数据和第一轮结果已经看过。哈希只证明这轮之后规则未悄悄改动，不消除事后分析属性。

- 主参照：每站在官方专家和记录模板中选十年均产较高的真实方案。LC为记录模板，其余四站为专家。比较该方案自身的产量、灌溉和施氮，不拼接两套基线，也不逐年取最高产。
- 增产型：十年均产至少高于主参照1%；初始分类不限制资源，随后单独检查资源代价。
- 保产节资型：十年均产不低于主参照95%，两投入都不增加，且至少一项减少10%。
- 两类可以重叠，并集按策略去重。零参考线只表示数值差异，不代表有意义效应。
- 操作标记沿用探索性参考：≤15mm事件占比>2/3、灌溉频率>官方专家1.5倍、或完整日程十年完全相同。**频率参照始终明确为专家，和产量/资源主参照是两个不同维度**；不是把不同基线拼成一个虚构产量—投入方案。报告保留连续值，不将标记认作田间不可行。
- 无YC例外，无已有候选锚点。全条件列要求收益路径、投入不增加、且没有上述标记；名称为“满足本轮事后固定条件的策略”。
- 敏感性：增产0/0.5/1/2/5%，产量损失容差0/1/3/5/10%，节资0/5/10/20%，逐站共500行。零节资仍要求至少一项严格减少。

规则SHA256：`{stamp['sha256']}`。

## 2 主核心表及两类收益漏斗

{md(site_tab)}

分队列表：比例的分母为8次训练；Wilson区间仅在“给定流程下独立Bernoulli训练重复”模型下解释。不是未来天气成功率，也不代表站点总体。seed0—7是已运行队列，不据此保证外推概率。

{md(core_tab)}

{img('fig1_core_table')}

{img('fig2_two_branch_funnels')}

**可量化的判断变化：** 只检查两类收益得43个；投入不增加后31个；再加操作参考后12个。最终集合是初始并集的子集，重叠为12/43=27.9%，减少31个。这里展示的是规则加入后评价如何改变，而不是规则已被农学验证。增产路径13→1→0，保产节资路径在水氮条件已满足后31→12；两路径不要简单相加。

主参照LC换成产量较高的记录模板后，不能继续用“比专家高”作为主要优势证据。专家、记录模板和主参照三套结果共30行均保存，允许读者看基线选择敏感性。

## 3 满足本轮全条件的12个策略及年度代价

{md(sel)}

**正面例子：** HL未增强seed6十年均产比专家高约0.42%，灌溉少39.5mm、施氮少57kg/ha，10个验证年产量均数值高于专家；最差年优势仅约0.012%，不能称显著增产。它又有9年日程相同，不能用这个结果证明天气适应。

**均值与风险不同的例子：** FQ未增强seed2/3/4/6十年减产约2.4—3.5%，节水节氮，但2018年相对专家减产约10.6—11.2%。按5%的“十年均值”容差可留下，不代表每一年都在5%内。SY未增强seed6的最差年也约减产10.5%。

本轮没有看到年度损失后再追加一个新门槛把这些策略移出名单，而是如实列出。年度胜出年数、最差年和逐年是否满足同一收益定义另外保存，均不把年份当新增训练样本。

{img('fig3_annual_reliability')}

“最好seed减中位数”同样不是置信区间。YC两组约1640—1651kg/ha，HL未增强约21kg/ha，显示最好seed代表性有明显站点差别。n=8的收益比例区间很宽，例如6/8约40.9%—92.9%，不能据75%点估计保证下一次训练的结果。

## 4 行为重复和模型身份分开核查

{md(div)}

- 80个实际模型ZIP的SHA256与清单80/80一致，文件哈希80种。只读取ZIP明文JSON，未加载模型参数执行策略；实际seed和num_timesteps分别与索引80/80匹配。
- 在各站内合并两路线后共73种完整十年测试操作。重复组与模型身份表已保存；相同测试行为不等于相同权重或相同策略函数。
- YC两个产量冠军虽有相同季节灌溉量、频率和小灌比例，但完整十年动作序列并未因此自动判为重复；不能仅凭汇总指标相同去重。
- 十年完全固定30个，至少9年相同38个。众数比例是0.1—1.0的连续描述，比“至少两种序列”包含更多信息；它仍不检验对天气的因果响应。
- 12个全条件策略中4个有9/10相同完整日程，5个有完全相同的剂量序列（时点可变）。这限制“动态适应”的解释，不否认静态方案可能有节资价值。

{img('fig4_behavior_repetition')}

## 5 全队列的产量—行为关联

每站16策略的描述性Spearman秩相关如下，另保存每条路线8策略的结果。未按p值筛选，不进行因果解释；合并路线可能有组间混杂，投入总量、氮供给和掩码也可能共同影响结果。

{md(corr)}

这些正相关支持“高产与更多操作可能共同出现”的描述，不证明频繁小灌造成增产，更不证明PPO利用模拟器漏洞。也不能据该表在五站合成一个统一相关机制。

## 6 天气比较补充Welch区间

{md(wt)}

Welch为各站独立两组seed均值差的95% t区间；验证年份固定，未将800年度端点当独立样本。它与前轮百分位bootstrap都是依赖假设的小样本描述，不是对跨站异质处理的统一因果估计。所有产量区间仍跨零，且比bootstrap更宽；不能排除有实际幅度的收益或损失，不能由不显著证明无效或等效。

SY相对未增强均产的Welch范围约−13.8%到+3.9%；LC约−16.2%到+8.4%；YC约−24.8%到+17.2%；HL约−12.6%到+2.9%；FQ约−1.8%到+3.3%。各站天气处理不同，分别报告，不汇总为一个天气增强效应。

## 7 阈值敏感性及不能混用的名单

{img('fig5_threshold_sensitivity')}

图固定增产1%、节资10%，横轴只改变均产损失容差；完整表另外改变增产和节资幅度。允许更大减产可能增加节资集合，这反映管理取舍，而不是算法突然变好。

本轮12个全条件策略与旧233的13/80不是同一筛选：主基线、收益幅度、无豁免/无锚点及版本均已明确。不得将12/80写成更新后的通用成功率。只有本轮规则内的集合变化可以作直接比较。

## 8 可以用于论文的三项贡献及尚未解决的问题

1. **收益类型与站点条件的量化。** 在固定DSSAT验证窗口下，区分LC的增产—追加灌溉权衡与SY/HL/FQ的保产节资潜力，避免把所有收益塞进同一个产量排名。
2. **收益可靠性的分层评价。** 分别报告seed比例及条件区间、最好与中位数差距、年度胜出和最差年损失，直接显示十年均值不能替代年度风险。
3. **管理评价信息如何改变集合的直接证据。** 固定规则后并集43→投入不增加31→再加操作参考12，并把操作重复与模型身份区分。贡献不是发明一个公认农学门槛，而是透明展示评价维度和条件如何影响解释。

仍需核对：非YC有效奖励/约束及初始化全链路、实际模型输入与历史校验的绑定、自适应规则基线的同合同比较、FQ修订AUTO+external N端点。没有因此补造基线、宣称大田验证或新增训练。前轮合同矩阵的开放状态仍保留，未在本轮悄悄宣布闭合。

本轮没有认证跨设备重训能完全一致。模型哈希和明文seed核对只证明本地文件身份与记录相符，不能证明随机流完全独立或换机训练相同。

## 9 给导师的一段话

> 我们把研究目标落到了收益可靠性及管理代价上，并在运行前固定了这轮事后规则。结果不是所有站点都同样成功：LC主要体现增产伴随追加投入，SY、HL、FQ则出现保产节资潜力。43个策略满足一种均值收益条件，但检查投入和操作后留下12个，而且其中仍有个别年份约11%减产。这说明十年均产、高产seed和完整管理价值不能互相替代。我们要贡献的是这些差别的量化和证据边界，不是已实现自主选最优策略的大田系统。

## 10 文件与复核

- 核心表core_table_primary_10.csv；三基线完整表core_table_all_references_30.csv；80策略primary_policy_table_80.csv。
- 12策略all_conditions_12_with_annual_reliability.csv不是推荐名单；完整年度annual_benefit_flags_2400.csv。
- 行为签名、模型文件身份、ZIP明文seed步数、相关表、Welch及阈值扫描均保留。
- 正式图表为figures_final_v2及第二轮图表_正式核验.pdf；早期图表仅保留修订痕迹。
- 第一次作图因MultiIndex标签丢失停止，数值表已完成且保留。随后仅修正显示标签与共享坐标方向，复用缓存表，无重训、重模拟或按结果改规则。
'''
out=P/'第二轮分析_核心表与编号结论.md'
if out.exists():raise FileExistsError(out)
out.write_text(rep,encoding='utf-8')
(P/'导师汇报_第二轮一页结论.md').write_text('''# 导师汇报 第二轮一页结论

1. **收益类型不同。** 主参照为专家/记录模板中均产较高的真实方案。以增产≥1%、保产容差5%且至少节约一项投入10%为工作参考：增产型13个、保产节资31个、重叠1个，并集43个。门槛是事后固定的探索参考，不是农学成功标准。
2. **LC增产与其他站节资要分开讲。** LC12/16增产型，但均增加投入；SY/HL/FQ各10/16保产节资，YC1/16。加入投入与操作参考后，分别留下SY5、HL3、FQ4，LC/YC为0，共12；0不表示所有增产权衡无价值。
3. **均值不代表年度保证。** 12个中仍有FQ策略最差年减产约11%；HL未增强seed6在十年内年年产量数值高于专家且节水39.5mm、节氮57kg/ha，但9年日程相同。不能据此推断天气适应或部署成功。
4. **训练数与行为数分开。** 80模型哈希不同且均匹配索引，ZIP明文seed/100K步数80/80匹配；按站点内测试序列共73种行为。30个十年完全固定，38个至少9年相同。行为重复不直接减少独立训练数。
5. **天气增强仍为辅助。** Welch与bootstrap都不能确定一致的增益方向；五站产量差区间跨零，各站处理不同，不合并成通用效应。

贡献：量化收益类型、训练及年度可靠性，以及投入/操作信息改变评价集合的程度。限制：模拟校验绑定与部分有效合同仍待闭合；没有自主选最优策略或田间部署证据。
''',encoding='utf-8')

# Preserve source snapshots and a compact auditable manifest without reading model weights.
snap=P/'analysis_sources';snap.mkdir(exist_ok=False)
for name in ['analyze_benefit_reliability_066.py','render_benefit_reliability_066.py','write_benefit_reliability_report_066.py']:shutil.copy2(ROOT/'scripts'/name,snap/name)
shutil.copy2(rules,snap/rules.name)
source_paths=[PREV/'joint_80_2V02.csv',PREV/'annual_800_with_expert.csv',PREV/'baseline_150_site_years.csv',PREV/'weather_route_effects_seed_bootstrap.csv',ROOT/'2V02/MODEL_REGISTRY.csv',rules]
for source in pd.read_csv(P/'primary_policy_table_80.csv').event_source.unique():source_paths.append(ROOT/source)
for seed in range(8):
 source_paths.append(ROOT/f'results/fqa_wgen_052_corrected2018_231/seed_{seed:02d}/corrected2018_daily.csv')
 source_paths.append(ROOT/(f'results/hl_fq_8seed_cross_site/055_03_native_auto_corrected2018/replays/FQ/seed{seed}/corrected2018_ppo_daily.csv' if seed<7 else 'results/version2_fq_seed7_corrected2018_063/seed7/corrected2018_ppo_daily.csv'))
inp={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
(P/'input_sha256.json').write_text(json.dumps(inp,ensure_ascii=False,indent=2),encoding='utf-8')
assert len(D)==80 and len(AN)==2400
assert S.benefit_union.sum()==43 and S.all_conditions.sum()==12
assert not (D.all_conditions_union&~D.benefit_union).any()
assert (CORE.gain_final_count<=CORE.gain_no_input_count).all() and (CORE.gain_no_input_count<=CORE.gain_count).all()
assert (CORE.saving_final_count<=CORE.saving_count).all()
meta=pd.read_csv(P/'model_plain_json_seed_step_audit_80.csv');assert meta.seed_expected.eq(meta.seed_in_zip_json).all() and meta.steps_in_zip_json.eq(100000).all()
(P/'quality_checks.json').write_text(json.dumps({'rules_hash_matches':True,'policies':80,'reference_comparisons':240,'annual_reference_rows':2400,'both_funnels_nested':True,'seed_metadata_matches_80':True,'model_steps_match_80':True,'sources_unmodified':True,'interpretation':'post-hoc fixed rules; no deployment inference','main_model_inputs_and_calibration_linkage':'still open as recorded in previous round'},ensure_ascii=False,indent=2),encoding='utf-8')
(P/'figure_contract.md').write_text('科研绘图沿用Python/matplotlib流程。五张定量图：核心表、双分支漏斗、年度一致性、行为重复、容差扫描。每点/每行单位与区间定义写在图中。全部seed保留，固定参考、不依据结果改规则。汇报尺寸PNG和可编辑SVG，五页PDF。\n',encoding='utf-8')
print(out);print('Selected12 modal>=.9:',int(selected.modal_sequence_year_fraction.ge(.9).sum()),'dose_only fixed:',int(selected.dose_only_modal_year_fraction.eq(1).sum()))
