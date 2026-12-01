# 103 内存容错实现与放行证据

已保留098的92880步中断试验，未尝试伪造100K或从普通ZIP精确续跑。

## 实际通过的检查
- 099控制测试：三次暂停超过测试alarm时限，恢复正常；遥测陈旧识别正常。
- 099真实HL2K A/B：各2016步，三次暂停；全部逐步行、年份序列、最终policy及optimizer tensors相同。
- 100首次恢复失败：遗漏SB3 Monitor.needs_reset等回合状态。原失败日志保留，未启动正式训练。
- 101修正恢复：1008步完成更新后保存模型、optimizer、Python/NumPy/Torch RNG、年份RNG、当前回合动作、last_obs及Monitor状态；测试进程退出77后重新启动，通过动作重放重建DSSAT，再训练至2016。逐步轨迹、最终policy及optimizer相同。此证据范围仅HL seed0，未声称其他站恢复等价。
- 102生产watch函数：子进程实际暂停2.5秒超过1.5秒active deadline仍完成；累计active clock不计暂停；外层resources不再以host低内存断言杀worker。
- 102完整真实HL smoke：注入低内存后暂停64.197秒，恢复后2016行训练日志门槛及2014/2018/2023三年评估通过，原文件hash不变。与099无暂停control逐步行完全相同，policy.pth及policy.optimizer.pth成员二进制完全相同。
- 103遥测启动检查：缺失、坏JSON、过期返回等待状态，不终止任务。最初仅等待队列的启动错误已归档至results/four_site_forecast_103_20261023_startup_telemetry_race，未训练。

## 当前生产行为
新代码scripts/run_four_site_forecast_103.py、manage_four_site_forecast_103.py及monitor_forecast_host_memory_103.py；独立结果results/four_site_forecast_103_20261023。

启动新任务要求Windows可用RAM连续300秒>=3072MiB。运行中低于1024MiB或遥测失联，在env.step之前/rollout边界协作暂停，flush日志并撤销待恢复alarm；连续60秒>=2048MiB恢复。模型及DSSAT仍留内存，不重置年份或环境。两层active wall clock扣除暂停时间。自身RSS/线程/磁盘等硬门槛仍保留，真实OOM或断电不能绝对保证不丢进程。

每完成1008步的PPO更新边界保存独立recovery_<step>包：model.zip、state.pkl、COMPLETE。恢复函数src/forecast_recovery_101.py已经上述HL故障注入验证；进程死亡后需显式核验恢复，控制器不自动重试或静默重训。恢复包由本项目生成，pickle只用于可信本地实验数据。尚未声称所有站点/seed都完成独立恢复等价测试。

Windows遥测额外记录占用前十个进程的名称、PID、创建时间、RSS及私有内存，以及commit使用；不记录页面或命令行。仅本批遥测进程有显式清理，未结束用户其他应用。

103队列已启动，现场确认waiting_for_host_memory，尚无训练或DSSAT进程；每十分钟进度汇报已恢复。满足启动内存条件后，HL先smoke再正式八seed，然后LC、YC、FQ。

## 可查证结果
- results/hl_pause_equivalence_099_20261023/result.json
- results/hl_recovery_101_20261023/result.json
- results/pause_supervisors_102_tests_20261023/result.json
- results/four_site_forecast_102_20261023/qa_result.json
- results/four_site_forecast_102_20261023/qa_equivalence.json
- results/telemetry_startup_103_test/result.json
