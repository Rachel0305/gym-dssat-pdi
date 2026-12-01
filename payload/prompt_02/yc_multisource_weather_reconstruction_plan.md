# YC 多源官方气象数据重建计划（003_04）

## 目标

利用三类同站点官方气象数据产品，重建可用于 WGEN 参数估计的 2004–2013 YC 日天气候选数据。

## 已有数据

1. ChinaFLUX 2003–2010：30 min / daily / monthly / yearly。
2. 禹城站 1998–2006 气象和太阳辐射监测数据。
3. 禹城站 2005–2022 大气环境要素观测数据集。

## 本轮解决三个阻塞

- ChinaFLUX 两个温度字段与传感器高度的映射。
- 2004–2010 仍未解决的 35 个降雨缺口。
- 2011–2013 的 RAIN / TMAX / TMIN / SRAD 可靠来源。

## 核心原则

- 只使用 2004–2013 train 信息。
- 禁止使用 2014–2023 validation。
- 同站点不同产品先交叉验证，再决定来源优先级。
- 每一天、每个变量都保存 provenance。
- 不把 monthly/yearly 降水反推为日值。
- 不把缺测自动处理为 0。
- 不覆盖生产 WTH。
- 本轮不生成最终 CLI、不运行 WGEN、不运行 PPO。

## 通过标准

若形成完整、无缺测、无泄漏、来源可追溯且 QC 通过的：

`yc_wgen_fitting_weather_2004_2013.csv`

则状态为：

`PASS_YC_2004_2013_WEATHER_RECONSTRUCTION`

下一轮进入：

`003_05_yc_train_only_cli_and_wgen_pilot`

即 train-only `.CLI`、weather seed 101–105、3–5 套 WGEN pilot、DSSAT smoke。
