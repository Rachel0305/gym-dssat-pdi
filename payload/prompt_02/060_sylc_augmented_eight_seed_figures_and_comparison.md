# 060 SY/LC天气增强八种子结果汇总、既有站点格式图表与备份

用户授权编写并执行，格式内容仿照已完成站点。只分析与确定性回放，不训练、不改变原结果。先SY再LC，每seed独立子进程，线程1、RSS1536MB、单seed900秒；失败保留日志并停止。

审计059完整16seed/64checkpoint/640验证年度及模型hash；未增强seed0使用046_10/053_00，seed1–7使用231扩展，同站合同剔除任务标识和seed后必须相同，年份2014–2023及四checkpoint齐全才能配对。冻结农业输入、四基线和对应文件hash。所有seed和年份保留，不挑选最优checkpoint作为主结果，主结果统一100K。

复用231 SY/LC五情景绘图与回放代码，保留每seed十年逐日面板、指标与管理图、daily/events/season/gaps、源出处和audit；基线冻结，原自动基线仅在五情景存档保留。主报告仿照231 HLA/FQ已完成增强站点四情景：Null、Recorded、Expert、PPO，逐年五指标图、十年均值与eight_seed_comparison.csv。100K PPO的WP_ET必须来自精确回放Summary.OUT ETCP，回放yield、I、N对照059保存结果，不一致停止。

增加增强/未增强配对表：四checkpoint共640配对行，主100K160配对行；逐seed十年均值、八seed均值与样本SD、逐年变化、yield/I/N/PFP_N、100K WP_ET。更高yield不能单独称综合改善；不报告未精确回放checkpoint的WP_ET。

输出独立results/sylc_external_weather_060，原图库和索引不覆盖；生成本阶段gallery、README、中文执行报告、manifest、资源记录、所有16包和汇总hash验证压缩备份。图表检查数量、年/seed覆盖、CSV数值、抽样视觉QA，确认无NaN图表或混站排名。全部完成后报告实际结果与资源限制。
