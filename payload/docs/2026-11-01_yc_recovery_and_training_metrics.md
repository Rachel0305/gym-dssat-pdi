# YC新增批次的恢复包与训练指标

从正式seed9起生效，seed8原训练进程未热修改。seed8原本已有TensorBoard曲线，包括train/approx_kl、entropy_loss、policy_gradient_loss、value_loss、loss、clip_fraction、explained_variance与learning_rate。

## 训练指标

各seed training/historical/ppo_seed_N/training_metrics.csv每轮PPO更新记录timesteps、updates、approx_kl、entropy_loss、entropy_estimate、policy_gradient_loss、value_loss、loss、clip_fraction、clip_range、explained_variance、learning_rate。entropy_estimate=-entropy_loss，是SB3熵损失符号转换，不与loss混淆。TensorBoard继续保留。batch根为2V02/results/yc_historical_seed8_15_20261101。

## 恢复包

在完成PPO更新的rollout边界约每5000步保存一次（通常5040步间隔），另在训练结束保存。路径为每seed的recovery/step_NNNNNN/，latest.txt指向最新完整包。包包含model.zip（网络、优化器及SB3训练计数）、Python/NumPy/Torch CPU随机数状态、完整已执行动作序列、调度位置及SHA256清单。先写临时目录，完整后原子改名，再更新latest指针。保留旧包，不删除训练证据。一般最多损失最近约5000步；保存期间若中断使用前一个完整包。

DSSAT进程内存无法直接序列化，恢复时重建相同历史天气环境并回放包内全部动作，不重新进行这些步骤的PPO更新。这部分回放需要时间。核对最后观测（atol=1e-7,rtol=0）和调度位置通过后恢复随机数和优化器状态，继续剩余训练；不一致则停止，不从零重训。恢复前归档训练指标与episode表的中断尾部，继续日志不与已重做尾部混淆。固定100K报告checkpoint规则保留。

## 验证范围

独立432步恢复冒烟：全部432动作回放后最后观测与调度位置匹配。继续到576步，与同seed从头不中断的576步参照相比，策略参数最大绝对差0.0。验证见recovery_smoke_validation/recovery_verification.json及continuation_verification.json。该小规模检查不保证所有平台、软件变更和中断形式下位级复现；每次实际恢复仍执行运行时核对。验证不改变正式seed结果。

## 中断后恢复

确认原批次进程已停止且Docker可用，在项目根执行：

    docker exec -w /workspace nifty_taussig python -u scripts/run_yc_additional_seeds_8_15_20261101.py --stage resume-batch

该入口检查是否仍有活动批次，若有则拒绝启动；跳过已完成训练与评价的seed，对存在恢复包的未完成seed续训，再运行后续尚未启动的seed。已存在训练文件却没有恢复包时拒绝从零启动。seed8未启用新机制，若它中断不能假称支持完整包恢复。运行错误写failure文件，批次停止并保留日志。不按评价收益自动重训或调参。

代码：scripts/yc_rollout_recovery_20261101.py；scripts/run_yc_additional_seeds_8_15_20261101.py。原批次入口已备份至backups/yc_seed_recovery_20261101/runner_before_recovery.py。
