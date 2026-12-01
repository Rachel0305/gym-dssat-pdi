# 039 HLA 2013 已选大雨日原件与量级复核

## 目标和范围

只审 HLA 2013 年 014 冻结的 15 个已选降水 ≥20 mm 事件，特别是 2013-07-30 的 178.2 mm。回答每个值在原始 D222 中是否真实存在、旧/新快照是否一致、半日分量是否闭合，以及已有 NOAA 和区域参考资料能支持到何种程度。不得据区域格点或 UTC 日值直接修正站点观测。

## 冻结输入与检查

- 014 `high_rain_event_qa_2013.csv`、`daily_source_selection_after_014.csv`、`gsod_crosscheck.csv`。
- `data/external/cern_d222/raw/excel.xls`（旧 D222）与 `data/external/人工大气观测降雨蒸发能见度日值.xls`（10 月 7 日五站当前快照），直接读取原工作簿相应 HLA 行。
- NOAA GHCN-Daily 同站 `CHM00050756.dly` 及本事件用到的次级 `CHM00050854.dly` 原始 PRCP 日记录；从原文件解析值与质量标记。
- 023 已冻结的 HLA GPCC/CPC 逐日最近格点与 3×3 范围，仅作为区域背景。
- 027 关于 `20-20合计(mm)` 的正式观测口径及此批 Excel 日期锚点仍待证实的结论。

先保存所有输入 SHA-256、原工作簿 sheet/行号；事件集合须与 014 的 15 日一致。对本地 D222 选值核对旧原件；对 GHCN 回退选值核对原始 `.dly`，不得误认为每个事件都源于 D222。输入不符则记录失败并停止。所有原始文件只读。

## 逐事件复核

1. 读取旧/新 D222 的 `20-8`、`8-20`、`20-20`、`8-8` 原格值；区分数值零、空白和异常，检查 `20-8 + 8-20 = 20-20`，给出算术残差。
2. 比较旧/新 D222 同日期值，检查是否有重复日期或缺行。当前快照与旧表同源链，数值一致只能确认版本稳定，不能充当独立雨量验证。
3. 对照原始 GHCN 50756 PRCP 及质量标记、014 GSOD 同日及相邻 UTC 日、023 两种格点的同日及邻日背景。保留各自日期/观测日界、空间尺度及资料链区别，不设事后容差来把任何参考强制判为“真值”。
4. 对每个事件分开给出 `source_transcription_status`、`component_closure_status`、`magnitude_adjudication_status`；没有同一仪器原始观测簿或可信独立本站日记录时，量级标为未独立裁决。尤其不能因原表分量相加或旧新版相同就确认 178.2 mm 的物理真实性。

## 输出和停止条件

仅在新目录 `results/hla_heavy_rain_event_reaudit_039/` 输出 `run_audit.py`、`input_manifest.json`、`event_evidence_matrix.csv`、`final_gate.json`，另写中文报告 `docs/hla_heavy_rain_event_reaudit_039.md`。保留 15 日全集，不挑事件；报告 178.2 mm 的原件分量、同站 GHCN/GSOD 和 GPCC/CPC 对照及无法判定的原因。

不修改 D222、WTH、清洗天气、CLI 或旧结果；不运行 WGEN、DSSAT、PPO。只有得到可审计的原始观测簿/站点质控证明后，才另议正式降水源或重拟合。事件量级不能裁决时，2013 provenance 与正式训练门禁保持未通过。
