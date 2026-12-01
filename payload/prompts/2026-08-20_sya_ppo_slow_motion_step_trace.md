# Task 193：SYA PPO 慢放逐步决策记录

## 目的

不修改 PPO，不重新训练 PPO，只把已有 checkpoint 的一次完整生育季决策过程逐日展开，回答：

> 每一天 PPO 看到了什么？哪些动作可以做？每个动作的概率是多少？它最后为什么选了这个动作？执行后 reward、作物状态和累计灌溉发生了什么变化？

## 实验要求

- 使用 Task191 已有的 100K 训练模型目录；
- 先做一个天气情景的慢放：`original`（2005）；
- checkpoint：1000、2000、5000、10000、50000、100000；
- 每个 checkpoint 从播种开始独立回放到收获；
- 使用确定性动作，记录 PPO 实际执行的 argmax 动作；
- 保持 Task191 的 reward、观测、动作网格、gap=1、施肥间隔7天、灌溉上限240 mm；
- 不训练、不修改模型、不修改天气和环境；
- 代码必须按“创建环境—读取观测—读取 mask—读取概率—选择动作—执行一步—记录结果”的顺序书写，方便导师逐行查看和调试。

## 每一天必须记录

1. checkpoint 和 DAP；
2. 环境提供的主要状态字段；
3. PPO 输入向量原值；
4. 当前 rain；
5. action mask；
6. 所有合法动作及其概率、logit；
7. PPO 选择的动作；
8. 灌溉量和施氮量；
9. 当天 reward 及可读取的 reward 分量；
10. 执行动作前后的 GRNWT、SWFAC、NSTRES；
11. 累计灌溉和累计施氮；
12. 是否达到收获或 episode 结束。

## 输出

- `daily_step_trace.csv`：每个 checkpoint 的逐日决策表；
- `policy_action_probabilities.csv`：逐日、逐合法动作的概率和 logit；
- `checkpoint_action_summary.csv`：每个 checkpoint 的动作序列、首次灌溉、首次达到240 mm等摘要；
- `193_live_trace.txt`：适合直接打开查看的逐步文本日志；
- `193_result.json`：运行状态和输出索引；
- `docs/193_sya_ppo_slow_motion_step_trace_record.md`：详细实验记录。

## 解释边界

本轮只展示 PPO 如何做决定，不证明动作是最优的，也不修改 PPO。不同 checkpoint 的闭环回放可能进入不同作物状态，因此 checkpoint 之间的概率比较主要用于观察学习过程；如果需要严格在同一状态比较，应另做固定历史前缀的 policy comparison。
