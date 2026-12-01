# YC ChinaFLUX 气象数据重建计划（003_03）

## 当前判断

本阶段不再直接尝试生成 `.CLI`，而是先利用新下载的 ChinaFLUX 多时间尺度气象数据，重建并核验 YC 的日尺度 `RAIN / TMAX / TMIN / SRAD`。

## 已检查到的关键现象

- 四个压缩包均覆盖 2003–2010。
- 2004 年 ChinaFLUX 年值降水为约 846.2 mm，与旧 YC `.WTH` 的约 67.4 mm 显著不同。
- 日值文件只有日平均气温，因此 `TMAX/TMIN` 需要从 30 分钟数据推导。
- 30 分钟太阳辐射单位为 `W m-2`，需要积分转换为 DSSAT 的 `MJ m-2 d-1`。
- 日值降水不能直接盲信；预检查发现至少 2007 年日值逐日汇总与 monthly/yearly/30min 明显不一致。
- 30 分钟降水仍存在 `-99999` 缺测，因此新数据也必须经过完整 QC，不能自动补零。

## 数据源优先级

1. `YCA_M_30min.zip`：主要重建源。
2. `YCA_M_daily.zip`：日尺度交叉检查。
3. `YCA_M_monthly.zip`：月尺度一致性检查。
4. `YCA_M_yearly.zip`：年尺度一致性检查。
5. 项目旧 `CNYC*.WTH`：用于差异追踪，不作为新真值。

## 输出目标

形成独立的：

`YC weather for WGEN fitting candidate`

本轮不覆盖生产 `.WTH`，不生成最终 `.CLI`，不启动 PPO。

## WGEN 拟合窗口

重点比较：

- Option A：2004–2010 ChinaFLUX-only，共 7 个原训练年份。
- Option B：2004–2013 hybrid，需要继续解决 2011–2013。

只有数据 QC 通过并由用户确认拟合窗口后，才恢复 `.CLI → WGEN pilot → DSSAT smoke → PPO` 流程。
