# Task 191：SYA 平衡六天气情景 gap=1 PPO 100K 训练长度验证

## 给 Terra 的执行任务

请在当前项目中完成并运行一个从零开始的 100K timesteps PPO 训练，用来最终判断 Task190 的 50K 结果是否仍会随着训练步数增加而改善。

本任务是训练长度对照，不是 reward、观测、动作空间或 action mask 改造。除总训练步数和检查点外，所有设置必须与 Task190 完全一致。

## 1. 研究问题

Task190 已经显示：2K 到 50K 有小幅改善，但 50K 仍然在早期耗尽240 mm灌溉额度，天气响应弱，且 10K–50K 存在波动。

本任务只回答：

> 继续训练到100K后，收益、动作时序和天气响应是否还会稳定改善？如果仍不改善，是否可以把“训练步数不足”排除为主要原因？

## 2. 必须保持不变的设置

严格复用 Task190 的设置：

- 站点：SYA
- 2005年基准天气派生的六个情景：original、early_dry、mid_dry、late_dry、early_wet、mid_wet
- 一个 PPO 混合训练六个情景，固定 deterministic round-robin 顺序
- seed=0
- gap=1；施肥间隔7天；季节灌溉上限240 mm
- reward、observation、direct rain observation、action grid、physical gate、PPO网络和超参数全部不变
- 保持 Task190 的 `ent_coef=0.02` 及其他 PPO 参数
- 从零开始训练，不要把50K policy简单当作初始模型

必须先核对实际 Task190 config，而不能只根据文件名猜测：

- Task190 config：`configs/190_sya_balanced_irrigation_gap1_50k_learning_curve.json`
- Task190 wrapper：`src/run_190_sya_balanced_irrigation_gap1_50k_learning_curve.py`
- Task190结果：`benchmark_results/190_sya_balanced_irrigation_gap1_50k_learning_curve/`
- Task190学习曲线：`benchmark_results/190_sya_balanced_irrigation_gap1_50k_learning_curve/evaluation/190_learning_curve_by_checkpoint.csv`

## 3. 新文件和输出目录

不得覆盖 Task190 或其他已有结果。建议创建：

- prompt：`prompts/2026-08-20_sya_balanced_irrigation_gap1_100k_learning_curve.md`
- config：`configs/191_sya_balanced_irrigation_gap1_100k_learning_curve.json`
- 主脚本：`src/run_191_sya_balanced_irrigation_gap1_100k_learning_curve.py`
- 实验记录：`docs/191_sya_balanced_irrigation_gap1_100k_learning_curve_record.md`
- 输出目录：`benchmark_results/191_sya_balanced_irrigation_gap1_100k_learning_curve/`

如果输出目录已存在，停止并报告，不要删除、覆盖或清空。

## 4. 训练和检查点

总训练步数：`100000`

至少保存以下 checkpoint：

`1000, 2000, 5000, 10000, 20000, 30000, 40000, 50000, 75000, 100000`

不能只保存100K最终模型。50K和75K用于与Task190直接对照，100K用于最终判断。

## 5. 运行前检查

先完成以下检查并写入实验记录：

1. 新脚本语法检查；
2. config确认 `total_timesteps=100000`；
3. 确认 seed=0、六情景manifest、gap=1、灌溉上限240 mm；
4. 确认 reward、observation、action grid、PPO参数与Task190一致；
5. 确认新输出目录不存在；
6. 使用Docker解释器：

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python -m py_compile src/run_191_sya_balanced_irrigation_gap1_100k_learning_curve.py
```

如果 preflight 失败，先修正新文件并记录原因，不要直接启动100K，也不要盲目重复运行。

## 6. 执行命令

只启动一个训练进程，使用：

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_191_sya_balanced_irrigation_gap1_100k_learning_curve.py --config configs/191_sya_balanced_irrigation_gap1_100k_learning_curve.json
```

如果发生 OOM、DSSAT错误、输入文件错误或进程中断：

- 保留已有日志、checkpoint和中间结果；
- 记录具体训练步数和错误；
- 不要删除已有输出；
- 不要自动重复启动多次。

## 7. 每个 checkpoint 的学习曲线

至少生成逐 checkpoint 的 CSV/JSON，字段包括：

- checkpoint步数；
- 六情景平均、最小、最大 final_grnwt；
- 六情景平均、最小、最大 profit；
- 总灌溉量、首次达到240 mm的DAP；
- 总施氮量和 PFP_N；
- action diversity；
- DAP1之后 action change rate；
- 六情景天气 response rate；
- DAP97/104 是否只剩 no-op；
- 是否出现收益下降、动作固定或策略坍缩。

优先复用Task190的训练和评估代码，只在外层修改100K训练长度和检查点，不要重新实现DSSAT环境。

## 8. 结论判别规则

在记录中明确判断：

### 支持“训练仍不足”

如果50K到75K再到100K出现持续且有意义的改善，例如收益、产量、灌溉时序和天气响应同步改善，且早期耗尽灌溉上限的现象明显缓解。

### 支持“问题不只是训练步数”

如果50K、75K、100K指标基本平台化，且仍然早期耗尽240 mm、后期只剩no-op、天气响应弱，则不能再把主要问题归因于2K或50K太短。

### 支持“训练中途坍缩”

如果某一中间checkpoint明显优于后续checkpoint，随后 action diversity、weather response 或收益系统性下降。

如果100K未完成，只能报告“100K训练未完成”，不能把中途结果当作100K结论。

## 9. 实验记录要求

`docs/191_sya_balanced_irrigation_gap1_100k_learning_curve_record.md` 必须写清楚：

1. 实验目的；
2. 与Task190相比唯一改变是什么；
3. prompt、config、主脚本和复用代码；
4. 输入天气manifest和action safety；
5. 实际运行命令；
6. preflight结果；
7. 是否达到100K；
8. 1K至100K各checkpoint结果表；
9. 50K、75K、100K的直接比较；
10. 是否仍有早期固定灌水和后期no-op；
11. 失败、修正和重跑情况；
12. 对“训练步数是否仍是主要问题”的明确结论；
13. 下一步是否转向critic校准、时间信用、reward或action mask审计。

## 10. Terra完成后的回报格式

请回报：

- 实际创建/修改的文件；
- 实际运行命令；
- 是否达到100K；
- checkpoint列表；
- 关键学习曲线文件；
- 50K、75K、100K关键指标；
- 是否出现策略改善、平台或坍缩；
- 对“训练步数不足”的最终判断；
- 后续是否还需要critic校准审计。
