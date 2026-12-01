# 082：完美天气预报实验的文献依据

检索日期：2026-10-22。用途：设计SY单站新增信息水平对照，不为已有5K结果补做有效性背书。这里只做方法定向检索，不声称系统综述或穷尽检索。原研究多为单独灌溉，本项目水氮联合决策是方法迁移，不能直接套用其增益幅度。

## 检索和证据边界

关键词组合包括：crop / maize / irrigation scheduling / reinforcement learning / perfect weather forecast / perfect foresight / forecast horizon / value of information。
通过网页检索访问期刊、作者机构及会议原始来源；专用CrossRef/Scopus学术连接器本会话未提供，未声称调用过。没有登录机构账号、绕过付费墙或安装软件。部分全文访问受限；下面逐条区分摘要、可检索正文和全文。

### R1 Cai, Hejazi & Wang (2011)

Value of probabilistic weather forecasts: Assessment by real-time optimization of irrigation scheduling. Journal of Water Resources Planning and Management 137(5), 391–403.
DOI：[10.1061/(ASCE)WR.1943-5452.0000126](https://doi.org/10.1061/(ASCE)WR.1943-5452.0000126)。
原始依据：[作者机构Illinois记录及摘要](https://experts.illinois.edu/en/publications/value-of-probabilistic-weather-forecasts-assessment-by-real-time-/)。证据层级：机构元数据和摘要，未读全文。

方法要点：玉米灌溉的实时模拟优化使用未来1—7天降雨，比较无雨预报、历史集合、不完美预报和完美预报。预报价值随年份及提前期改变。
设计启示：需要同一决策框架的信息水平对照、多个年份，并同时看经济与用水；不能用一个打乱样本推断预报价值。我们的零向量组是无信息通道，不等同于文中的“无雨预报”假设。

### R2 Wang & Cai (2009)

Irrigation scheduling—Role of weather forecasting and farmers' behavior. Journal of Water Resources Planning and Management 135(5), 364–372.
DOI：[10.1061/(ASCE)0733-9496(2009)135:5(364)](https://doi.org/10.1061/%28ASCE%290733-9496%282009%29135%3A5%28364%29)。
原始依据：[作者机构记录及摘要](https://experts.illinois.edu/en/publications/irrigation-scheduling-role-of-weather-forecasting-and-farmers-beh)。证据层级：机构摘要，未读全文。

方法要点：用SWAP模拟2002—2006年玉米，并将7天预报决策与假设完美两周及全季预报的优化结果比较。
设计启示：有限提前期完美预报和全季事后知情是不同信息水平。不能把本项目PF7称为全季理论最优。

### R3 Anupoju, Kambhammettu & Regonda (2021)

Role of Short-Term Weather Forecast Horizon in Irrigation Scheduling and Crop Water Productivity of Rice. Journal of Water Resources Planning and Management 147(8), 05021009.
DOI：[10.1061/(ASCE)WR.1943-5452.0001406](https://doi.org/10.1061/%28ASCE%29WR.1943-5452.0001406)。
原始依据：[期刊可检索摘要及作者信息](https://ascelibrary.com/doi/10.1061/%28ASCE%29WR.1943-5452.0001406)。证据层级：期刊摘要/元数据；直接全文访问403。

方法要点：SWAP稻田模拟比较IMD的1、3、5天预报、忽略预报的常规灌溉和假设完美5天参考。
设计启示：提前期必须明确，同长度的完美信息是参考场景；研究目标不是验证预报模型准确率。稻田阈值及其收益不能直接移植至本项目玉米水氮管理。

### R4 Kelly, Foster & Schultz (2023)

Assessing the value of adapting irrigation strategies within the season. Agricultural Water Management 275, 107986.
DOI：[10.1016/j.agwat.2022.107986](https://doi.org/10.1016/j.agwat.2022.107986)。卷期年份2023，在线发表2022-11-01。
原始依据：[作者机构论文记录](https://research.manchester.ac.uk/en/publications/assessing-the-value-of-adapting-irrigation-strategies-within-the-/)及[Kelly博士论文对应方法章节](https://pure.manchester.ac.uk/ws/portalfiles/portal/234007118/FULL_TEXT.PDF)。证据层级：论文机构摘要；博士论文的可检索正文段落；期刊全文下载链接未成功，不能声称通读正式论文全文。

方法要点：AquaCrop-OSPy玉米管理比较跨历史天气优化的固定规则与季内调整，并考虑完美全季预知。博士论文对应章节额外采用每7天重新优化，并加入7天完美预报；7天之后仍需应对37个历史天气情景。
设计启示：完美信息仍有时间边界；强无预报基准不可缺少，信息额外价值可能有限。每周重优化频率与预报提前期是两个量。本项目保持每日决策，不照搬每周动作或其优化器。

### R5 Saikai, Peake & Chenu (2023)

Deep reinforcement learning for irrigation scheduling using high-dimensional sensor feedback. PLOS Water 2(9), e0000169.
DOI：[10.1371/journal.pwat.0000169](https://doi.org/10.1371/journal.pwat.0000169)。
原始依据：[期刊全文](https://journals.plos.org/water/article?id=10.1371/journal.pwat.0000169)。证据层级：正文可读。

方法要点：APSIM小麦使用1981—2010年训练、2011—2020年逐年评估；原文以随机策略进行重复测试。这不是完美预报试验。
设计启示：训练天气与评估天气分开，逐年保留结局。我们的策略采用确定性评估，不机械照搬其30次随机执行重复，更不能把执行重复当作训练seed重复。

### R6 Alshehri (2026)

Deep Reinforcement Learning with Weather Forecasts and Budget Pacing Improves Irrigation Scheduling Under Water Scarcity. Water 18(16), 2031.
DOI：[10.3390/w18162031](https://doi.org/10.3390/w18162031)。
原始依据：[期刊正文可检索内容](https://www.mdpi.com/2073-4441/18/16/2031)及[版本记录](https://www.mdpi.com/2073-4441/18/16/2031/notes)。作者Abdulelah S. Alshehri；版本记录2026-08-19，与本次检索日期不冲突。证据层级：检索接口返回方法/讨论正文段落，直接打开429，未获得PDF。

方法要点：PPO新增未来7天平均降雨/ET信息，由模拟天气轨迹生成，没有外部误差模型；同时新增预算节奏特征。论文明确该比较估计的是整套特征增补效果，不能单独归因天气；验证轨迹也用于选择模型。
设计启示：本项目只改变未来信息，不同时新增预算特征或改网络；不挑最佳seed/checkpoint，不把验证集称独立测试集。不采用文中的合成天气路线。

### R7 Agarwal et al. (2021)

Deep Reinforcement Learning at the Edge of the Statistical Precipice. Advances in Neural Information Processing Systems 34.
作者：Rishabh Agarwal, Max Schwarzer, Pablo Samuel Castro, Aaron C. Courville, Marc G. Bellemare。
原始依据：[会议论文页面](https://papers.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html)及[作者方法页](https://agarwl.github.io/rliable/)。证据层级：会议摘要与作者方法页，未全读补充材料。

方法要点：有限训练重复下，单点平均值可掩盖显著不确定性，需报告分布与区间。
设计启示：seed0阶段只作筛查；未来跨seed核验要保留全部运行，不挑最好者。3个seed也只是初步稳健性检查，不是文献保证的充分样本量。

## 本项目采用与不采用

采用：有限提前期真未来天气、同管理框架信息对照、训练期气候态参考、全部评估年份、预先固定预算与终点、收益和资源并报。
不采用：把打乱当主对照、把气候态当无雨、全季未来优化冒充7天预报、合成天气扩增、换奖励/预算让预报更容易赢、挑最优seed/checkpoint。

没有一篇上述文献直接规定本项目必须100K、3组、3seed或1%/10%门槛。这些均是本项目的预算和决策设计，须与文献事实分开。

## 检索失败及保留限制

- ASCE直接全文请求403：使用期刊检索摘要及作者机构记录，不补造正文细节。
- MDPI直接HTML请求429、PDF不可访问：使用同一出版方检索返回正文及版本记录；不声称已下载通读。
- Manchester期刊PDF链接返回内部错误；ScienceDirect正式论文页面403：只采用机构摘要及明确标识的博士论文可检索方法段落。
- 尝试直接打开Kelly 2024机构路径未成功，未纳入核心依据。
- 初次本地检索误写046_02脚本名，随后用rg定位src/run_sya_ppo_configured_046_02.py。未运行该脚本、未发生模拟或结果覆盖。
