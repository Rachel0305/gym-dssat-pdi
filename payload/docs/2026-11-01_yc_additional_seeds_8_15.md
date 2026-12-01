# YC历史训练新增八seed批次

用户授权新增训练；编号8—15（共8个，8—16为9个）。沿用原历史组核心参数、奖励、动作网格和约束，CPU串行；每seed100K，报告固定100K及2014—2023完整评价。保留所有结果，不覆盖0—7，不以产量好坏终止批次，不自动调参。

入口：scripts/run_yc_additional_seeds_8_15_20261101.py。
输出：2V02/results/yc_historical_seed8_15_20261101/。
状态：以batch_status.json为准；每seed独立日志seed_N.log；smoke_gate.json记录2K预检。
资源：1线程，进程树RSS达到3000MB则停止；Docker沿用原8GiB限制，未修改系统或Docker配置。

原004_03脚本归档副本的ROOT指向2V02，但其中缺032_21年份表。首轮失败记录保留；将ROOT及canonical导入指向完整项目，原冻结historical schedule仍读取004_03归档。2K smoke完成后，effective_ppo、reward、action_grid、action_safety、normalization、schedule_seed六项与原seed0快照严格一致，才允许启动正式批次。

新增数据作为补充批次单独报告；原结果与所有新增seed共同纳入证据。验证年份已使用过，不能将新增批次称全新未触碰的最终测试。训练开始不等于已证明跨站可用性。
