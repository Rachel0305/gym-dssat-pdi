# SY已有检查点同状态诊断

对象固定：seed1/4通过参照，seed3/6停滞，seed5/7退化；25/50/75/100k共24模型。
训练CSV缺完整mask，因此改用已有评估JSONL完整观测与mask。固定从每个seed的25/100k、2014–2023，按step三阶段(<45/45–89/90+)与mask是否唯一合法分层，每层取首2个状态。取样不依赖奖励或模型表现；所有模型比较同一集合。
输出每状态合法动作策略熵、noop概率、argmax、critic；相邻检查点KL(old||new)，分层汇总；记录来源、模型哈希。
已有轨迹剩余回报仅作离线参考。混合源状态上的critic误差是off-policy，不能等同原训练explained variance。源模型相同的样本用于argmax回归验证。
串行单模型、单线程、CPU；不安装软件，复用已有容器；不训练、不DSSAT、不改变模型，不恢复优化器。不触碰运行中DDQN。
无法反演更新级KL/clip fraction。低熵不能单独判失败。源轨迹匹配未通过时停止结论。
执行：docker exec -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python scripts/diagnose_sy_checkpoints_067.py
