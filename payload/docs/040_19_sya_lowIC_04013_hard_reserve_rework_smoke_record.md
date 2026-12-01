# 040_19 SYA lowIC 040_13 hard-reserve 分支返工 smoke 记录

## 结论

- 状态：`smoke_pass_input_path_verified`。
- 本任务没有做正式科学判断，只验证 040_13 hard-reserve 分支返工时能否真正使用当前 lowIC 输入。
- 2K smoke 在容器 `b2fd6726c8c1` 的虚拟环境 `/opt/gym_dssat_pdi/bin/activate` 中完成。
- 容器内检查确认 SYA2014 checkpoint1000/2000 的 rendered template 均为 `LOWIC`，不是 `ORIGIN`。

## 为什么要做这一步

040_18 已经证明旧 040_13 结果实际渲染到了 ORIGIN IC，因此旧 040_13/040_14/040_15 不可继续作为当前 lowIC 证据。正式重跑 100K 前，必须先证明新输出目录和输入路径干净。

## 执行命令

```bash
cd /workspace/src
source /opt/gym_dssat_pdi/bin/activate
python run_sya_lowIC_ppo_early_irrigation_hard_reserve_mask_040_13.py \
  --timesteps 2000 \
  --checkpoint-steps 1000,2000 \
  --suffix lowic_rework_04019_smoke2k
```

## 输出

- 训练/评估目录：`benchmark_results/040_13_sya_lowIC_ppo_early_irrigation_hard_reserve_mask_lowic_rework_04019_smoke2k/`
- 脚本自动生成记录：`docs/040_13_sya_lowIC_ppo_early_irrigation_hard_reserve_mask_lowic_rework_04019_smoke2k_record.md`

## 输入路径核查

容器内检查：

```text
/workspace/benchmark_results/.../SYA_2014_032_10_ckpt1000_eval/...jinja2 -> LOWIC
/workspace/benchmark_results/.../SYA_2014_032_10_ckpt2000_eval/...jinja2 -> LOWIC
```

## 注意

Windows 宿主机侧曾出现 `Get-ChildItem` 能列出 `.jinja2`、但 Python `Path.exists()` 判断为 false 的同步/路径异常。训练和 DSSAT 运行均在容器内进行，因此本次以容器内检查为准。后续正式任务也应优先在容器内做 rendered template 和 DSSAT snapshot 检查。

## 下一步

允许进入正式 100K 返工，但必须：

1. 使用新的唯一输出目录或后缀；
2. 不复用旧 daily cache；
3. 训练前运行 source preflight；
4. 训练后立刻抽查 rendered template 为 LOWIC；
5. 关键评估保存 DSSAT 原始输出快照。
