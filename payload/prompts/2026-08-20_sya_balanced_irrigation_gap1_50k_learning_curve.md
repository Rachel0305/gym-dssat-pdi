# Task 190：SYA 平衡六天气情景 gap=1 PPO 50K 学习曲线

## 给 Terra 的执行任务

请在当前项目中完成并运行一个 50K timesteps 的长训练，用来判断 Task188 的 2K PPO 是否只是训练不足。

本任务必须保持单因素原则：只把训练步数从 2000 增加到 50000，其他设置全部沿用 Task188。不要顺手修改 reward、观测、动作网格、天气情景、采样顺序、随机种子、PPO 超参数或 action mask。

## 1. 研究问题

Task188 的 PPO 在 2K smoke 中出现了早期连续灌溉、较早用完 240 mm 灌溉额度、天气响应弱和最终收益较差的现象。

本任务只回答一个问题：

> 随着训练从 2K 延长到 50K，PPO 是否逐步学会更合理的策略，还是仍然固定在低质量策略，或者中途先改善后坍缩？

不要在本任务中直接修改奖励函数或重新设计动作空间。

## 2. 必须保持不变的设置

- 站点：SYA
- 作物/品种：沿用 Task188
- 基准天气：2005 年
- 天气情景：Task188 的六个情景，保持相同 manifest 和固定轮换顺序：
  - original
  - early_dry
  - mid_dry
  - late_dry
  - early_wet
  - mid_wet
- 仍然是一个 PPO 混合训练六个情景，不是六个独立 PPO
- seed：0
- reward：沿用 Task188，禁止修改
- observation：沿用 Task188，禁止增加或删除变量
- action grid：沿用 Task188
- action safety：沿用 Task188 的 gap=1、施肥间隔7天、季节灌溉上限240 mm
- PPO 网络结构、learning rate、gamma、gae、clip、entropy、batch、epoch 等参数：沿用 Task188
- 训练方式：从零开始训练，不能直接把 Task188 的 2K policy 当作已经训练好的初始模型；如果代码无法保存/恢复 optimizer state，不要伪装成连续训练

输入和对照来源：

- Task188 prompt：`prompts/2026-08-20_sya_balanced_irrigation_gap1_smoke2k.md`
- Task188 config：`configs/188_sya_balanced_irrigation_gap1_smoke2k.json`
- Task188 wrapper：`src/run_188_sya_balanced_irrigation_gap1_smoke2k.py`
- Task188 2K 对照输出：`benchmark_results/sya_balanced_irrigation_gap1_smoke2k/`

先阅读上述文件和 Task188 实际结果，确认实际运行参数后再写代码。不要根据文件名猜参数。

## 3. 输出目录和文件保护

新任务建议使用：

`benchmark_results/190_sya_balanced_irrigation_gap1_50k_learning_curve/`

不得覆盖 Task188 或其他已有结果。新建的脚本、配置、记录文件也不得覆盖已有文件，建议使用：

- `src/run_190_sya_balanced_irrigation_gap1_50k_learning_curve.py`
- `configs/190_sya_balanced_irrigation_gap1_50k_learning_curve.json`
- `docs/190_sya_balanced_irrigation_gap1_50k_learning_curve_record.md`

如果目标输出目录已存在，停止并报告，不要删除或覆盖。

## 4. 检查点必须保留

总训练步数：`50000`

必须保留以下 checkpoint：

`1000, 2000, 5000, 10000, 20000, 30000, 40000, 50000`

不能只保存 50K 最终模型。每个 checkpoint 都要有清晰的步数标记，并能被后续独立读取。

## 5. 运行前检查

在长训练前完成并记录：

1. Python 语法检查；
2. 配置检查，确认 `total_timesteps=50000`；
3. 确认六情景 manifest、seed=0、gap=1、240 mm 上限；
4. 确认输出目录不存在；
5. 确认 Docker 解释器可用：

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python -m py_compile src/run_190_sya_balanced_irrigation_gap1_50k_learning_curve.py
```

如果 preflight 失败，先修正新建文件并记录失败原因；不要重复启动长训练。

## 6. 执行命令

使用项目约定的 Docker Python，不要在宿主机使用另一套 Python：

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_190_sya_balanced_irrigation_gap1_50k_learning_curve.py --config configs/190_sya_balanced_irrigation_gap1_50k_learning_curve.json
```

只启动一个 50K 训练进程，避免并行运行造成内存爆炸。若出现 OOM、DSSAT 错误或输入文件错误：

- 保留已经生成的日志和 checkpoint；
- 停止本次运行；
- 在实验记录中写清楚错误发生在哪个训练步数；
- 不要自动重试多次。

## 7. 每个 checkpoint 必须检查的结果

至少生成一个学习曲线 CSV/JSON，逐 checkpoint 记录：

- 训练步数；
- 六情景平均、最小、最大 final_grnwt；
- 六情景平均、最小、最大 profit；
- 总灌溉量及其 DAP 分布；
- 总施氮量及其 DAP 分布；
- PFP_N；
- action diversity；
- DAP1 之后的 action change rate；
- 六种天气情景之间的 action response rate；
- 是否提前达到 240 mm 灌溉上限；
- 是否出现后期固定动作或 action mask 只剩 no-op。

如果已有 Task188/Task186 代码能够生成这些字段，优先复用并在外层补充学习曲线汇总，不要重写底层 DSSAT 环境。

## 8. 结论判别规则

在实验记录中明确区分以下情况：

### A. 支持“2K 太少”

如果从 2K 到 5K、10K、20K 或更高步数，策略出现持续改善，例如灌溉时序更合理、profit 和产量提高、天气响应增强，并且没有明显后期坍缩。

### B. 支持“中途策略坍缩”

如果某个中间 checkpoint 明显优于后续 checkpoint，而后续出现固定灌水、action diversity 下降、天气响应下降或收益下降。

### C. 不支持“只是 2K 太少”

如果从 2K 到 50K，策略始终早期耗尽灌溉额度、天气不响应、收益没有改善，说明问题更可能在 action mask、observation、reward/time-credit 或训练流程。

### D. 训练仍未完成

如果因算力、OOM、DSSAT 或文件错误没有到达 50K，只能报告“训练未完成”，不能把中途结果当成 50K 结论。

## 9. 实验记录要求

`docs/190_sya_balanced_irrigation_gap1_50k_learning_curve_record.md` 必须详细写清楚：

1. 实验目的；
2. 与 Task188 的唯一变化；
3. 使用的 prompt、config、主脚本和复用脚本；
4. 输入天气 manifest、模型设置和 action safety；
5. 实际运行命令；
6. preflight 结果；
7. 训练是否达到 50K；
8. 每个 checkpoint 的结果表；
9. 训练过程中是否出现策略改善、固定或坍缩；
10. 失败、修正和重跑情况；
11. 本轮结论及其证据边界；
12. 下一步建议。

结论必须明确写出：当前结果支持“2K 训练不足”、支持“训练中途坍缩”、支持“问题不只是训练步数”，还是“由于训练未完成暂不能判断”。

## 10. Terra 完成后的回报格式

请回报：

- 实际创建/修改的文件路径；
- 实际运行命令；
- 是否达到 50K；
- 生成的 checkpoint 列表；
- 关键学习曲线文件；
- 失败和修正；
- 2K、5K、10K、20K、50K 的关键指标摘要；
- 对“2K 是否太少”的明确判断；
- 后续是否需要进行 critic 校准审计。
