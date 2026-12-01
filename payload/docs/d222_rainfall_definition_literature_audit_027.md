# D222 降水日值定义的文献与规范审计（027）

## 范围与判定

本次仅审计 HLA、FQA、YCA、SYA、LCA 的 `20-20合计(mm)` 定义及其作为日尺度作物模型输入的文献依据。未改动 D222、清洗天气、WTH 或历史实验结果；未运行 WGEN、DSSAT、PPO。逐条来源及适用边界见 [`literature_inventory.csv`](../results/d222_rainfall_definition_027/literature_inventory.csv)。

**结论：20–20 是中国气象业务正式使用的一种“日降水量”口径。** [GB/T 35221—2017 §4.2.1](https://www.cma.gov.cn/zfxxgk/gknr/flfgbz/bz/202209/P020220921689704350918.pdf)将除特定例外外的地面气象观测日界定在**北京时间 20 时**；[QX/T 119—2010 §3.4.2.10](https://www.cma.gov.cn/zfxxgk/gknr/flfgbz/bz/202209/P020220921544874991798.pdf)在地面气象资料格式中明确列出每日 `20～08`、`08～20`、`20～20` 降水量。更直接地，[QX/T 639—2022 §3.2](https://www.cma.gov.cn/zfxxgk/gknr/flfgbz/bz/202209/P020220921735132642319.pdf)和[QX/T 710—2024 §3.1](https://www.cma.gov.cn/zfxxgk/gknr/flfgbz/bz/202504/P020250419112435501232.pdf)均将其“日降水量”定义为**前一日 20 时至当日 20 时**的累积降水量，单位 mm。因此 `20-20合计(mm)` 不是因未采用 00–24 时就无效的日值，也不能在论文中称为 `calendar-day precipitation`（若该词意指 00–24 时）。这些标准确立一般业务口径，尚未直接确认本项目这份 CERN Excel 的每一行如何命名。

## 五个核心问题

| 问题 | 审计回答与证据限度 |
|---|---|
| `20-20合计(mm)` 是正式日降水量吗？ | **是，作为中国气象业务的 20 时日界口径。** QX/T 119 将 20～20 列为每日降水记录；QX/T 639 和 QX/T 710 明确定义 20～20 的日降水量。不能将此等同于 D222 每个单元格均已通过独立质控。 |
| 时间窗口是什么？ | 通行定义是**前一日 20:00 至当日 20:00，北京时间**；不是当日 00:00–24:00。日期 `d` 的一般业务含义是 `(d−1) 20:00 → d 20:00`。 |
| D222 Excel 日期标签对应哪个时间？ | **未由已取得的 CERN 原始字典直接确认。** [D222 官方元数据](https://www.cnern.org.cn/data/meta?id=17043)仅称逐日降水、雨量筒降雨时每日两次观测；[会同站 D222/D223 元数据](https://htf.cern.ac.cn/meta/metaData)列字段和单位，均未解释本 Excel 的日期锚点。026 的字段闭合和跨日关系支持“当日为 20 时结束日”的**内部推断**，但月末尚有 44 条跨日不闭合；不能把气象规范的一般当日口径提升为该导出文件的已证实字典。 |
| DSSAT 能接受吗？ | [DSSAT 最低天气资料要求](https://dssat.net/data/minimum-data/)是逐日降水总量（mm）；[DSSAT 天气模块说明](https://dssat.net/development/model-development/)将 `DATE` 写作 YYDDD、`RAIN` 写作逐日降水（mm）。所查官方说明**没有规定必须是 00–24 时**，因此 20–20 观测日值在格式与变量定义层面**有条件兼容**。文献并未给出“可忽略日界与其他天气变量错位”的保证，也未直接对 CERN D222 作兼容性认证。 |
| 论文方法怎样写？ | 明示 D222 来源、人工观测、20–20 mm 口径、日期未经平移、空白处理与站点版本差异；不要写成 00–24 时自然日降水。建议文本见下节。 |

## CERN 与农业模型的证据边界

[CERN D222 官方元数据](https://www.cnern.org.cn/data/meta?id=17043)将数据命名为“人工大气观测降雨蒸发能见度日值”，说明逐日降水总量由雨量筒测量，每日两次。由此可把项目字段描述为“CERN 人工观测日降水”，但它本身没有发布本 Excel 的 20–20 日期锚定或空白码定义。[会同站元数据](https://htf.cern.ac.cn/meta/metaData)与五站原表字段一致性相呼应，却同样没有补足这两个定义。气象归档标准 QX/T 119 的数值编码单位为 0.1 mm，与 D222 Excel 表头的 mm 不同；归档标准里的零雨/缺测码**不能转用于 D222 空白单元格**。

DSSAT 及[APSIM 的官方天气输入示例](https://docs.apsim.info/docs/usage/met/csvweather)均以日期行给出日雨量 mm。这支持日尺度天气输入的常见形式，但**不能从格式要求推出所有日界任选、所有变量天然同步**。降水在 DSSAT 中参与逐日水分过程，20–20 累积雨量分配到哪一个 `DATE` 会影响事件与灌溉/施肥决策的相对先后；具体影响需在已确认日期锚定和 WTH 版本后另行评价。本次没有找到能直接证明“CERN D222 20–20 Excel 行应平移一天”的官方规定或可复核论文；不能据一般文献擅自平移。

## 论文方法文字

**建议中文：**“日降水量主要取自 CERN D222 人工观测的 `20-20合计(mm)`。中国地面气象观测以北京时间 20 时为一般日界，相关气象行业标准将日降水量定义为前一日 20 时至当日 20 时的累计量。历史天气处理链按 D222 原始日期标签赋予模型日序，未对降水日期平移；D222 此批 Excel 的日期锚定和空白单元格含义尚缺正式字典确认，旧清洗链曾将雨量空白置零。部分站点的最终 WTH 还包含后续天气修订，具体来源按站点及文件版本说明。”

**可用于英文方法段的谨慎表述：** “Daily rainfall was based primarily on the CERN D222 manual-gauge 20:00–20:00 total (mm), indexed by the source record date without shifting. This is an operational meteorological daily precipitation interval under Chinese standards, rather than a midnight-to-midnight calendar day. The date anchor and blank-cell semantics of this D222 export were not independently documented; legacy preprocessing treated blank rainfall entries as zero. Subsequent weather substitutions were tracked by site and weather-file version.”

`daily precipitation from operational meteorological observations` 比含有 00–24 暗示的 `calendar-day precipitation` 更准确；单用这句话仍不够，应紧跟具体 20–20 窗口及上述出处限制。若方法段只描述某个实验，须以该实验实际使用的 WTH 版本核对来源，不能将 “primarily” 解释为五站每一天都是未修订 D222 数值。

## 五站影响与后续证据门槛

026 审计已确认五站原表均有四个降水字段，旧清洗链均选择 `20-20合计(mm)`，且 6,268 个非空合计与同日两段算术闭合；跨日 `8–8` 核查 6,246 条中 44 条不闭合、均位于月末。HLA/FQA/YCA/SYA 主线 WTH 与 D222 **非空日**同日期数值一致；LCA 主线 WTH 后续发生大量修改，不能统称为原始 D222。以上数据来自[026 五站审计](five_site_rain_semantics_audit_026.md)，本次未重算。

| 站点 | 仅因“20–20 不是 00–24”是否须重处理？ | 仍需单独解决的限制 |
|---|---|---|
| HLA | 否；20–20 本身是正式业务日值 | 日期锚定/空白语义待原站确认，缺失和补值来源仍须按版本追踪 |
| FQA | 否 | 日期锚定/空白语义待确认，既有极值与降水可信度审计不因此解除 |
| YCA | 否 | 日期锚定/空白语义及月末例外待确认 |
| SYA | 否 | 日期锚定/空白语义和 WTH 版本出处待确认 |
| LCA | 否 | 主线 WTH 已有后续天气改写，须逐版本追踪；不能据 D222 定义直接替最终 WTH 背书 |

**决策门槛：** 不因 20–20 的日界定义单独废弃五站历史结果或启动批量重处理；这也**不是**五站最终 WTH 全面通过降水来源审计的结论。若获得 CERN D222 正式日期/空白说明或原始观测簿，先对实际使用的各版本 WTH 建立日期、雨量来源和缺测处理对照，再决定是否需要隔离重建与重评。任何后续模拟均需另立任务；本次没有进行。

机器门禁见 [`final_gate.json`](../results/d222_rainfall_definition_027/final_gate.json)。
