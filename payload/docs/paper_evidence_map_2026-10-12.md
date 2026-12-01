# 五站点 PPO 水氮管理论文：文献与结果证据提纲

日期：2026-10-12。状态：写作工作底稿；不替代冻结实验记录，不构成预注册方案。

## 一句话论证

在五个中国农田站点的 DSSAT 模拟中，我们评估了 PPO 水氮管理策略在不同站点、训练天气路线和随机初始化下的产量、投入及操作行为；结果显示可用策略具有站点与 seed 依赖性，WGEN 天气增强没有带来一致收益。本文评价的是站点适用性和 seed 稳健性；各站独立训练，不宣称未经训练的跨站点迁移。

## 与文献的关系

| 文献 | 已核对的研究内容 | 本文由此提出的问题 |
|---|---|---|
| Gautron 等，*Learning Crop Management by Reinforcement: gym-DSSAT*，https://openreview.net/pdf?id=4vNeWNQc3U | 建立 DSSAT 强化学习环境，并指出有限历史天气可能造成过拟合；作物管理需要多指标评价。 | 将五站、十验证年和多 seed 的结果完整展示，而非仅展示单次最优。 |
| Tao 等，IJCAI 2023，DOI 10.24963/ijcai.2023/691，https://www.ijcai.org/proceedings/2023/691 | 以 DSSAT、RL 和模仿学习优化玉米灌溉与施氮，强调实际可观测信息与可部署性。 | 在模拟收益之外审查操作次数、剂量和跨年响应；不声称本文策略已完成田间验证。 |
| Saikai 等，*PLOS Water* 2023，DOI 10.1371/journal.pwat.0000169，https://journals.plos.org/water/article?id=10.1371/journal.pwat.0000169 | 以 APSIM 小麦模型研究动态灌溉，使用独立训练与测试年份，并报告管理动作和效果。 | 固定验证年份，逐年呈现投入与产量，不以平均奖励代替管理解释。 |
| Kallenberg 等，*Environmental Data Science* 2023，DOI 10.1017/eds.2023.28，https://www.cambridge.org/core/journals/environmental-data-science/article/nitrogen-management-with-reinforcement-learning-and-crop-growth-models/358749FAFAA4990B1448DAB7F48D641C | CropGym 氮管理与专家实践比较，并考察气候变化下的域外表现。 | 同时审视资源与产量，避免仅凭减肥或增产判定综合优势。 |
| Balderas 等，*Smart Agricultural Technology* 2025，DOI 10.1016/j.atech.2025.100853，https://www.sciencedirect.com/science/article/pii/S2772375525000863 | 在 gym-DSSAT 中比较 PPO 与 DQN，水氮联合任务的算法排名不同于单项任务。 | 将 PPO 作为待评价方法，不预设其在联合管理任务中必然最优；本文没有同合同 DQN 对照，不能宣称算法优越性。 |
| Wang 等，*AgriEngineering* 2025，DOI 10.3390/agriengineering7080252，https://www.mdpi.com/2624-7402/7/8/252 | 将 WGEN 用于含天气不确定性的水氮管理 RL 研究。 | 检验天气多样化是否稳定改善固定历史验证年表现，而非假定 WGEN 必有正效应。 |
| *Field Crops Research* 2007，DOI 10.1016/j.fcr.2007.06.003，https://www.sciencedirect.com/science/article/abs/pii/S0378429007001001 | 多地点研究生成天气对 DSSAT 管理方案排序的适用性。 | 将生成天气的输入质量与最终策略效应分别评价；天气生成可用不等于 PPO 改进。 |

上表只概括原文直接支持的内容。正式引言仍需核对全文、作者与参考文献格式，并检索近年的直接相关研究；本文不能以“首次多站点”作为未经系统检索的创新主张。

## 实验总体与分母

- 五站：SY、LC、YC、HL、FQ。各站独立训练，验证窗口为 2014–2023 年。
- 已完成正式结果共 63 套：SY 历史 8、LC 历史 8、YC 历史 8 与 WGEN 8、HL 历史 8 与 WGEN 8、FQ 历史 7 与 WGEN 8。FQ 历史 seed7 停在 2K 预检，尚无 100K 正式验证。
- `233` 的 48 套、11 套暂时通过只覆盖六组各 8 seed：SY 历史、LC 历史、YC WGEN、HL 历史、HL WGEN、FQ WGEN。它不是 63 套完整实验的通过率；YC 历史与 FQ 历史未纳入该表。筛选规则为看过结果后的探索性规则。
- FQ 论文数值必须使用独立修正 2018 年输入后的十年统计；`233` 表中 FQ 原始零产量口径只能作为历史筛选记录，不能当作最终产量数字。原始输入未覆盖修改。

## 可直接写入结果的观察

| 结果主题 | 核心观察 | 证据 | 表述边界 |
|---|---|---|---|
| 五站可用性 | 在 `233` 探索性规则覆盖的 48 套中，11 套暂时通过：SY 2、LC 4、YC WGEN 1、HL 历史 3、HL WGEN 0、FQ WGEN 1。 | `docs/five_site_strategy_screen_233.md`; `results/five_site_strategy_screen_233/all_48_strategy_screen.csv` | 不能称预注册成功率；门槛敏感，完整 seed 均须报告。 |
| YC 天气增强 | `004_05` 原正式配对实验的联合成功标准为 0/8；观察天气下八 seed 均值从历史 6575.7 降到 WGEN 6328.5 kg/ha。后续固定模型分析中 WGEN seed5 十年均产约 8149 kg/ha、灌溉 165 mm，但十年动作固定。 | `docs/archive/yc_random_weather/yc_random_weather_experiment_chain_archive.md`; `results/yc_random_weather_ppo/004_05/paired_seed_performance_comparison.csv` | 单个农业候选不能覆盖整体负结果；原 `004_05` 实际逐日训练天气未完整归档，需单列复现限制。 |
| HL 天气增强 | WGEN 八 seed 十年均产的 seed 间均值约 6308 kg/ha；高投入 seed 多有频繁小灌，低投入 seed 则明显减产，探索性管理门槛 0/8。历史组有 3 套暂时通过。 | `docs/hla_wgen_training_053_record.md`; `docs/five_site_strategy_screen_233.md` | 不能把退化归因于唯一机制；WGEN 2013 降水补缺情景及 native FIELD 坐标限制需披露。HL 历史 seed5 动作间隔存在审计疑点。 |
| FQ 天气增强 | 修正 2018 后，WGEN seed4 十年均产 8181.2 kg/ha，专家 8140.1；灌溉 225 对 217 mm，施氮 240 对 245 kg/ha。其他 WGEN seed 可表现为固定低投入方案或频繁小灌。 | `results/fqa_wgen_052_corrected2018_231/eight_seed_comparison.csv`; `docs/231_hl_fq_sy_lc_revision_record.md` | +41.1 kg/ha 为描述性均值差，并伴随 +8 mm 灌溉；历史组仅 7 seed，不能声称完整八对八。历史 seed4 按相同规则事后可作为节资候选，但不属于原 48 套表。 |
| SY 与 LC | 两站历史天气八 seed 均完成；LC 多个 seed 高于专家均产，SY 只有少数 seed 略高于专家且候选数更少。 | `results/sy_lc_8seed_extension_231/five_scenario_figures_v2/{SY,LC}/eight_seed_ten_year_means.csv`; `docs/five_site_strategy_screen_233.md` | 两站当前 WGEN 拟合输入未满足既定质量门槛，不能写成“天气增强经实验证明无效”。 |

## 建议的结果章节

1. **输入与实验可比性**：五站数据、天气拟合门槛、训练路线、验证年份；明确 SY/LC 未进入 WGEN 正式训练的原因。
2. **完整多 seed 分布**：每组八 seed 的产量、灌溉、施氮和相对专家差值；FQ 历史组标明 7 seed。主文用分布图，补充材料给全部逐 seed/逐年表。
3. **管理行为与筛选敏感性**：灌溉次数、小灌比例、跨年完整动作序列；展示阈值变化对候选数的影响。
4. **天气增强的成对对照**：YC、HL、FQ 分站叙述，分开呈现 cohort 效应和单个候选；FQ 用修正后 2018 口径，避免混入旧零产量。
5. **失败模式及边界**：低投入低产、频繁小灌、固定十年模板；分别讨论观察结果与尚未验证的机制解释。

## 主文图表草案

- 图 1：五站数据与实验流程，清楚显示 63 个完成单元和 FQ 历史 seed7 缺口。
- 图 2：各站各训练路线八 seed 的十年平均产量相对专家差值，与灌溉、氮投入并列；FQ 历史 n=7。
- 图 3：操作合理性图（每年灌溉次数、≤15 mm 占比、跨年序列数），直接呈现高产但不可接受的策略。
- 图 4：YC/HL/FQ 天气增强的配对或同合同对照；只在真正成对且合同一致时画配对连线。
- 表 1：站点、数据年份、训练天气、WGEN 可行性、正式 seed 数与验证合同。
- 表 2：候选方案的产量、灌溉、施氮、WP_ET/PFP_N、操作指标与门槛状态；用脚注说明探索性筛选及指标缺失。

## 写作前必须保留的限制

1. 所有效果是 DSSAT 模拟结果，不能直接称田间实测增产或可部署策略。
2. 各站单独训练不检验模型向未训练站点迁移；seed 变化也不等于独立天气样本。
3. 当前 `233` 门槛来自结果之后；做阈值敏感性展示，避免把 11/48 当成可推广成功率。
4. 历史与 WGEN 对照先核对每站输入、模型、奖励、动作、安全约束及基线合同；不把不一致结果做无条件因果比较。
5. FQ 2018 修正依据及修正前后都要归档和披露；历史 seed7 尚缺正式结果。
6. 不能由现有结果断定天气增强退化的唯一机制；单个 seed 的正结果不代表 cohort 稳定改善。

## 下一份可执行写作材料

先生成一张覆盖全部 63 套正式结果的统一主表，逐行记录站点、训练天气、seed、验证合同、2014–2023 十年产量与投入、逐年波动、管理事件指标、结果来源及缺失原因。主表建好之后，用同一计算脚本生成图 2、图 3 与候选表，并将旧 `233` 筛选列作为独立、明确标注的探索性字段。此步只读现有结果，不重训。
