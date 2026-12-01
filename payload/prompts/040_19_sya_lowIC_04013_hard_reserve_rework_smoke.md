# 040_19 SYA lowIC 040_13 hard-reserve 分支返工 smoke

## 背景

040_18 证明 040_13 任务名虽然包含 lowIC，但 rendered template 属于 ORIGIN IC；因此 040_13 及其下游 040_14/040_15 不能作为当前 lowIC 条件下的可信结果。

## 目标

不直接重跑 100K。先用 040_13 同一 hard-reserve mask 逻辑，在全新输出目录中跑 2K smoke，验证：

1. 新输出目录不读取旧 daily cache；
2. rendered template 使用当前 lowIC；
3. 训练/评估链能完成；
4. 只有 smoke 通过后，才允许正式 100K 返工。

## 执行命令

在指定容器和虚拟环境内运行：

```bash
cd /workspace/src
source /opt/gym_dssat_pdi/bin/activate
python run_sya_lowIC_ppo_early_irrigation_hard_reserve_mask_040_13.py \
  --timesteps 2000 \
  --checkpoint-steps 1000,2000 \
  --suffix lowic_rework_04019_smoke2k
```

## 成功判据

- 命令正常结束；
- `rendered_inputs/SYA/2014/*/*.jinja2` 在容器内检查为 LOWIC；
- 若发现 ORIGIN，则立即停止，不进入 100K。

## 解释边界

该任务只验证返工路径和输入链，不用于判断 PPO 科学表现。
