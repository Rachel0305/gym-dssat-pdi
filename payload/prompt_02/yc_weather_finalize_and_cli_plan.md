# YC 2004–2013 天气定稿与 `.CLI` 准备计划（003_05）

## 本轮策略调整

不再要求每个官方产品值都必须证明为未经处理的原始观测。正式接受禹城站官方 QC 日产品作为可用数据源，只对真正缺失或非法的少量日期进行可追溯 gap filling。

## Source hierarchy

### 2004
- TMAX/TMIN：ChinaFLUX 30 min “近地面空气温度”，基于与官方日值产品的重叠一致性选择。
- SRAD：ChinaFLUX 30 min 积分。
- RAIN：完整 30 min 日聚合；剩余缺口用外部验证数据补齐。

### 2005–2013
- TMAX/TMIN/RAIN/SRAD：禹城站 2005–2022 官方日值产品。
- 官方产品中的 0 mm 降雨接受为正式发布值，不再要求逐日原始/插补标志。
- 只有缺测、负 SRAD 等真正异常值进入 gap filling。

## Gap filling

优先使用已有可信资料；否则采用可重复下载的外部日尺度数据。只填缺口，不替换官方完整记录。

外部源使用前必须在 2005–2013 train-only overlap 上做 bias / MAE / RMSE / correlation 或降雨事件一致性验证。

## 最终目标

生成完整的：

`yc_wgen_fitting_weather_2004_2013.csv`

并完成：
- 3653 天完整性
- 物理 QC
- 年/月气候统计
- gap filling 比例
- 2014+ leakage audit

## `.CLI`

天气 candidate 全部通过后，优先用 DSSAT / WeatherMan 官方流程生成 train-only `CNYC.CLI`。

若 WeatherMan 只能 GUI 操作，则输出中文逐步操作手册，不允许猜测参数。

## 下一步

若 `.CLI` 就绪：

`003_06_yc_wgen_seed_pilot_and_dssat_smoke`

执行：
- weather seed 101–105
- 同 seed 复现
- 不同 seed 差异
- 3–5 套 WGEN pilot
- 天气 QC
- DSSAT 单季 smoke

仍然不直接进入正式 PPO，直到 WGEN pilot Gate 通过。
