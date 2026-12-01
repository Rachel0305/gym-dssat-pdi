# 056 SY/LC固定增强天气注入与2K PPO smoke

用户授权编写并执行。先SY再LC，单进程CPU线程1，RSS1536MB/单站600秒。只smoke，不正式训练。

使用055已通过的全年WGEN结果，在新路径序列化WTH，日期按目标年份映射，闰年必须使用实际366天结果，禁止插值2月29日。仅覆盖新rendered训练天气副本，不修改原WTH；记录逐episode年份、weather seed、源天气hash和WTH hash。验证2014–2023使用原冻结天气。

保持SY046_10 originIC、LC053_00 lowIC PPO/奖励/观测/16动作/掩码合同。每次reset重新构造环境、最多缓存一个年度环境；以真实engine seed0训练2000步，保留1K/2K checkpoints及十年验证。

每个实际DSSAT状态按yrdoy对照运行WTH四变量，容差1e-4。状态不一致立即停止并保留失败。训练环境必须观察到至少两个不同weather seed的注入，闰年日期连续。初始工程注入与训练中逐日检查共用实际DSSAT证据，任何训练步前发现注入失败不得继续该站。

行为弱策略原样记录，不自动放行formal。保存训练步数、模型、逐日验证、weather manifest、hash/QC/资源gate；不做训练收益声明。阶段目录results/sylc_external_weather_056，报告docs/sylc_external_weather_056_execution.md。源脚本不改，原结果不覆盖。
