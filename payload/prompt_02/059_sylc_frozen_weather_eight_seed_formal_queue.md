# 059 SY/LC冻结天气增强八种子正式队列

用户明确授权编写并执行正式队列。使用057冻结库与058通过的seed0共享smoke证据，逐字段核对各seed合同，只允许任务标识和seed不同；不是伪造各seed独立smoke。补闰年实际注入门槛必须通过，启动每个worker前重查冻结hash。

顺序SY seed0–7，再LC seed0–7。每seed100K，25/50/75/100K四checkpoint各2014–2023十年历史验证。PPO/奖励/动作/观测/输入合同不变；抽样按057各seed计划，初始未训练环境不消费计划。单进程CPU线程1、单年度环境缓存、RSS1536MB、每seed7200秒；失败停止队列保留日志，禁止跳过弱seed或自行增加训练量。

每次复制WTH核对冻结hash，实际天气严格对应yrdoy前一天，四变量容差1e-4，空终止状态例外。所有训练回合对照年份切换日志。完成一个seed后校验四模型与hash、40验证年度、历史天气hash、采样顺序，并压缩备份模型/评估/daily/log/config；重复渲染输入保留在原实验目录，不全部重复压缩。

正式运行采用独立子进程控制器后台串行，保存queue_status.json、pid、逐seed资源记录和日志。只有所有16个seed和门槛完成才标COMPLETE；不得将启动当作训练完成。输出results/sylc_external_weather_059及benchmark_results/059{site}s{seed}_frozen_weather_augmented_100k。完成后再全种子汇总，不在本阶段声明改善或择优删种子。
