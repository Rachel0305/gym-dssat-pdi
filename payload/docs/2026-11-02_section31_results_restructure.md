# Results 3.1重构任务记录

日期：2026-11-02
执行范围：只复用现有汇总、冻结参照、已保存图表与逐日动作日志；没有训练PPO、运行DSSAT、改动奖励或动作约束，也没有修改冻结实验结果。

## 核心数据核对

从五站历史天气组的正式seed注册表筛出固定100K结果，每站8个唯一seed，共40个策略；直接按8个seed均值重算相对本站冻结参照的产量、灌溉和施氮差异。SY、HL、YC、FQ的主参照为Expert，LC为Farmer template。重算结果与任务表一致（HL施氮变化按一位小数为−31.6%）。五站PPO均值变化为：

|站点|参照|产量变化|灌溉变化|施氮变化|
|---|---|---:|---:|---:|
|SY|Expert|−2.75%|−35.0%|−31.1%|
|HL|Expert|−2.42%|−31.0%|−31.6%|
|LC|Farmer template|+1.40%|+36.6%|−34.0%|
|YC|Expert|−19.81%|−52.5%|−55.1%|
|FQ|Expert|−2.40%|−48.8%|−44.1%|

增产规则为平均产量≥主参照101%。N3保产节资规则为产量≥95%、灌溉和施氮均不增加、至少一项投入减少≥10%、小于等于15 mm灌溉事件占比≤2/3、灌溉事件频率≤Expert的1.5倍。候选数量与全seed原有N3标签逐站一致；两类在40个策略中无交集。数量依次为SY 1/8及4/8、HL 0/8及3/8、LC 6/8及0/8、YC 0/8及0/8、FQ 0/8及4/8。合计18/40个去重候选。阈值为事后探索筛选，不作预注册成功率或田间验证解释。

## 管理行为诊断

逐日动作日志各10年、共四个站点候选。代表策略由“候选集合中产量最接近候选产量中位数，平局取较小seed”规则选择：SY seed3、HL seed5、LC seed1、FQ seed2。按归档动作行复算，SY共103次灌溉，≤15 mm事件62次（60.2%），平均10.3次灌溉和6次施氮/年；HL平均6次灌溉、2次施氮/年；LC平均4.3次灌溉、1次施氮/年，均为45 mm单次灌水；FQ每年DAP 1记录一次45 mm灌溉和一次40 kg N ha⁻¹施氮，十年动作序列完全相同。SY小灌比率与先前63/103的汇总存在1次事件差异；本轮按当前所检查的归档动作日志复算为62/103（60.2%），结果采用本轮复核的日志值。

日志中，SWFAC>0.05与灌溉操作同日出现于LC的6/43个操作日，其他三站为0；NSTRES>0.05与施氮操作同日的计数四站均为0。该检查只提供同日共现描述。FQ 2018逐日日志的末日grnwt为0，与种子汇总记录不闭合；该年图示仅保留操作时序，不解释产量或天气响应。YC固定100K没有匹配的候选策略逐日动作日志，因此图中以缺失说明显示，不将缺失误画为0次操作。

另审阅已有YC seed4 75K checkpoint管理审计摘要：十年平均产量7840.1 kg ha⁻¹、灌溉135 mm、施氮240 kg N ha⁻¹，年均灌溉和施氮各4次，≤15 mm灌溉占比0。该策略仅作为独立探索性checkpoint标注，不计入固定100K候选数。没有发现覆盖五站统一历史天气队列的完整25K—100K checkpoint轨迹，故不据个别checkpoint作训练阶段总括结论。

## 图表与文本调整

- 表1作为全seed基线差异主表，统一标注每站冻结参照与8个100K seed分母。
- 表2作为候选数量主表，同时说明门槛条件、候选类别不重叠及探索性限制。
- 图1新增四站代表候选十年动作日历和YC证据缺失/筛选限制面板；FQ 2018斜线标注关闭失败。
- 图2复用已审阅的40-seed产量—灌溉、产量—施氮图，不增加或筛除策略点。
- 补充图S1复用400条已归档逐年产量差，统一五站坐标范围，展示seed间和年度差异。
- 补充表保留四类基线及全部seed的完整数值和候选审计。FQ旧四基线文件中的2018 Expert产量与冻结主参照序列不一致，故保留来源说明，不做严格跨源比较。
- Results 3.1按“全seed产量与资源权衡—真实动作记录—候选覆盖—站点/年份/训练阶段局限”组织。对候选优势和限制均用实际数字陈述。

## 当前科学结论

数据不支持“共享PPO固定训练配置在五站均稳定优于传统基线”的强结论。它支持更有限的陈述：不同站点可出现不同类型的竞争性候选组合；全seed结果体现明显站点依赖的产量—投入权衡；候选措施有可量化的真实动作特征，但其农学合理性并不均一。YC在固定100K的8个seed中没有策略通过两类探索筛选，且全seed平均产量低于Expert；SY代表候选仍有较高小剂量灌溉占比。此结果允许在Results中描述适用边界，不可把零散优选checkpoint冒充为独立验证成功。

## 证据限制与未完成项

1. 候选门槛是事后探索性规则，非预先注册的统计成功标准。
2. 操作和胁迫状态的同日共现不证明策略决策机制或因果适应性。
3. YC seed4 75K为孤立探索checkpoint，不属于固定100K分母；五站同批checkpoint轨迹尚无完整、可比的证据。
4. FQ seed2的2018逐日日志产量终值为0，限制该年日志的产量解释。
5. FQ旧基线汇总与冻结基线序列在2018存在来源差异；本轮不重新审计天气/基线来源。
6. 当前归档未找到与YC固定100K候选相匹配的逐日动作日志；不能从缺失记录推断“没有灌水/施氮”。

## 主要产物

- 论文稿：`results/section31_revision_20261102/section_3_1_final_zh.md`
- 表格：`table1_site_mean_changes.*`、`table2_exploratory_candidate_counts.*`
- 图1：`figure1_management_calendar.{png,svg,pdf}`及中文图注
- 图2：`figure2_yield_resource_tradeoffs.{png,svg,pdf}`及中文图注
- 补充图S1：`figureS1_annual_yield_difference.{png,svg,pdf}`
- 补充材料：四基线指标表、40 seed筛选审计、代表策略年度动作汇总、来源审计和数据血缘
- 可复现生成脚本：`scripts/restructure_section31_results_20261102.py`（完整产物）和`scripts/replot_section31_management_calendar_20261102.py`（基于事件CSV单独重绘图1）和`scripts/build_section31_restructure_briefing.mjs`（PPT生成）。
- PPT：`docs/2026-11-02_section31_results_restructure.pptx`


## 执行记录

日历图初次重绘命令使用了错误的工作目录并失败；从项目根目录重新执行后，确认原始动作事件表完整，生成图件未改动原始实验结果。

## 图1策略样例修订

根据后续反馈，图1不再采用“产量最接近候选集合中位数”的代表seed。复核了18个已通过既有增产或N3探索性筛选的策略之100K逐日日志后，改选SY seed6、HL seed5、LC seed7和FQ seed4。此次只调整案例图，不改变正式100K全seed比较、候选门槛或任何原始结果。

图示选择要求小剂量灌溉占比不高于1/3、灌溉频率不超过本站参照的1.5倍，并排除十年完全相同的年度操作序列；满足条件后优先保留年度操作变化较多的策略。这仅服务于图示案例，不构成新增性能门槛。四个策略分别有0%、16.7%、0%、0%的≤15 mm灌溉事件占比，以及8、6、7、2种年度操作序列。FQ seed4虽非完全相同的十年日程，但日程变化较少，图注对此作了说明；其2018逐日日志`grnwt=0`，该年只用于展示动作日期。

更新图表、程序和选择审计：

- `results/section31_revision_20261102/figure1_management_calendar.{png,svg,pdf}`
- `results/section31_revision_20261102/figure1_management_calendar_caption_zh.md`
- `results/section31_revision_20261102/figure1_candidate_policy_selection_audit.csv`
- `results/section31_revision_20261102/representative_management_events.csv`
- `results/section31_revision_20261102/representative_management_annual_summary.csv`
- `results/section31_revision_20261102/representative_management_behavior_summary.csv`
- `scripts/replot_section31_management_calendar_20261102.py`

修改前的图、逐日事件表、文稿、脚本、PPT和记录备份在项目内的`backups/2026-11-02_section31_calendar_selection_before_revision/`。没有训练PPO或运行DSSAT模拟。

## 3.1施氮日程专项核查（2026-11-02）

为回应“不同年度操作是否最多、施氮是否固定”的问题，将固定100K历史天气组逐日动作中施氮事件单独统计，并与灌溉事件及联合日程区分。四站SY、HL、LC、FQ的32个seed均有完整2014—2023逐日记录；YC的8个固定100K seed均未在注册checkpoint目录下找到匹配逐日日志。完整逐seed结果保存在`results/section31_revision_20261102/nitrogen_schedule_audit_all_40.csv`，可由`scripts/audit_section31_nitrogen_schedule_20261102.py`复现。

当前图示seed的独立施氮日程类型数依次为SY6=8、HL5=1、LC7=5、FQ4=2；没有一个达到10种/10年。HL5十年施氮日期与剂量完全相同（DAP2和8各120 kg N ha⁻¹）。LC7的82%施氮动作发生在DAP≤30，主要结构仍偏前置。FQ4所有施氮动作均在DAP≤23，且年度日程只有两种，前置特征明显。SY6每年固定DAP1施80 kg N ha⁻¹，其他两次施氮日期约为DAP31—57；其施氮日程在10年中有8种。

有更不重复的方案，但都伴随此前不希望展示的灌溉问题：HL seed4有9种施氮日程，但约14次灌溉/年、92.9%灌溉事件≤15 mm，且未通过既有候选筛选；LC seed6有4种施氮日程、DAP约17—55，但9.9次灌溉/年且89.9%为≤15 mm；FQ seed7有10种施氮日程且较多动作延至DAP32—73，但10.5次灌溉/年、90.5%为≤15 mm，未通过既有候选筛选。HL seed7只有两种施氮日程，较seed5稍有变化，但小灌占比为56.5%。因此本轮未擅自用这些折衷seed替换图示；施氮时间是否农学合理还需结合基肥设置及作物生育阶段审阅，DAP日历本身不足以判定其合理性。
