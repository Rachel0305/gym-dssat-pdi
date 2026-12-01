# Task 194：SYA PPO 学习过程第一步记录

## 1. 本次只做什么

本次不是诊断报告，也不是 PPO 性能比较。

本次只做 PPO 学习过程中的第一步：

```text
创建环境
  ↓
创建一个全新的 PPO
  ↓
让 PPO 与环境交互，收集 144 条数据
  ↓
计算每条数据的 return 和 advantage
  ↓
暂停
```

本次没有调用 `model.train()`，所以神经网络参数还没有更新。本次输出只是“第一次更新所需要的学习材料”。

## 2. 为什么是 144 条数据

当前 PPO 配置为：

- `n_steps = 144`：先收集 144 个环境步；
- `batch_size = 144`：一次更新使用这 144 条数据；
- `n_epochs = 5`：同一批数据在一次更新中重复使用 5 遍；
- `gamma = 1.0`：计算回报时不进行时间折扣；
- `gae_lambda = 1.0`：按照当前配置计算 advantage；
- `learning_rate = 0.0003`；
- `ent_coef = 0.02`；
- `clip_range = 0.2`；
- 网络结构：两个隐藏层，每层 64 个节点。

这些参数直接写在教学脚本顶部，方便逐行查看，不从一个复杂的配置函数中隐藏起来。

## 3. 实际使用的代码

主代码：

`src/run_194_sya_ppo_learning_step_by_step.py`

运行命令：

```powershell
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python -m py_compile src/run_194_sya_ppo_learning_step_by_step.py
docker exec -w /workspace nifty_taussig /opt/gym_dssat_pdi/bin/python src/run_194_sya_ppo_learning_step_by_step.py
```

脚本顶部有一个非常明确的开关：

```python
RUN_UPDATE = False
```

当前保持为 `False`，因此本次只收集数据，没有更新 PPO。

## 4. 每个变量是怎样取出来的

### 4.1 当前观测

在 PPO 和环境交互时，`collect_rollouts()` 内部保存当前动作之前的观测：

```python
pre_observation = np.asarray(self.locals["self"]._last_obs).reshape(-1).copy()
```

它就是 PPO 当前看到的输入向量，已经保存到 `observation_vector`。

### 4.2 PPO实际选择的动作

```python
action = int(np.asarray(self.locals["actions"]).reshape(-1)[0])
```

它是 PPO 在当前状态下实际抽取的动作编号。

本次训练阶段不是 `deterministic=True` 的最大概率动作，而是 PPO 训练时按照动作概率进行抽样。因此第一轮中可能看到不同的灌溉动作。

动作编号再转换为实际管理措施，例如：

```text
1  -> I0/N40
12 -> I45/N0
0  -> I0/N0
```

### 4.3 reward

```python
reward = float(np.asarray(self.locals["rewards"]).reshape(-1)[0])
```

它是环境执行该动作后返回给 PPO 的当天奖励。

### 4.4 PPO更新前的状态价值

```python
value_before = float(
    np.asarray(self.locals["values"].detach().cpu()).reshape(-1)[0]
)
```

它是 critic 对“从当前状态开始，未来大概能得到多少回报”的估计。

### 4.5 PPO更新前的动作概率

```python
probability_before = probabilities_for_one_state(
    self.model, pre_observation, action_mask
)
```

该函数直接读取 PPO 当前策略对每个动作的概率，并保存到 `all_action_probabilities_before`。

选中动作的概率还保存成 `probability_selected_before`。

### 4.6 action mask

```python
action_mask = np.asarray(
    self.locals["action_masks"]
).reshape(-1).copy()
```

它表示每个动作是否允许执行：

- `1`：允许；
- `0`：不允许。

例如：

```text
1111111111111111
```

表示 16 个动作都允许。

```text
1000000000000000
```

表示只允许 `I0/N0`。

### 4.7 old log probability

```python
log_probability_before = float(
    np.asarray(self.locals["log_probs"].detach().cpu()).reshape(-1)[0]
)
```

这是 PPO 保存下来的“这次实际动作在旧策略下的对数概率”。后面 PPO 更新时，会把更新后的概率与这个旧概率进行比较。

## 5. 当前实际输出

输出目录：

`benchmark_results/194_sya_ppo_learning_step_by_step/`

### 5.1 PPO参数

`ppo_parameters.json`

### 5.2 144条原始训练数据

`rollout_transitions.csv`

这个文件每一行对应一次环境交互，主要字段包括：

```text
rollout_step
action
reward
value_before
log_probability_selected_before
probability_selected_before
observation_vector
action_mask
all_action_probabilities_before
return_used_for_training
advantage_used_for_training
```

## 6. 先只看数据，不作诊断

第一行数据如下：

```text
step = 0
action = I0/N40
reward = -0.063200
value_before = 0.319356
selected_probability = 0.062626
legal_action_count = 16
return = 0.832088
advantage = 0.512732
```

这行的含义仅仅是：

1. 初始状态下 16 个动作都允许；
2. PPO按照当前概率抽到了 `I0/N40`；
3. 环境返回了 `-0.063200`；
4. critic当时给当前状态的估计是 `0.319356`；
5. 这条数据随后被计算出了 `return` 和 `advantage`。

第二行数据如下：

```text
step = 1
action = I45/N0
reward = -0.049500
value_before = 0.436453
legal_action_count = 4
```

这表示执行第一步以后，第二步只有 4 个动作允许。此时 PPO是在这 4 个动作中抽样，而不是在 16 个动作中抽样。

第三步以后，日志中多次出现：

```text
action = I0/N0
legal_action_count = 1
probability_selected = 1.0
```

这表示当前环境只留下一个合法动作。这里暂时只记录这一事实，不在本记录中判断它是 PPO 问题还是环境规则问题。

## 7. episode结束后的情况

本次 144 个环境步中，第 139 步出现了：

```text
done = True
```

但是 PPO 的 `n_steps` 仍然要求收集满 144 条数据，所以环境随后自动 reset，继续收集第 140–143 步。

因此，当前 144 条数据不是“一个完整生育季恰好 144 天”，而是 PPO 的一个固定数据批次。批次边界和生育季边界不是同一个概念。

## 8. 当前停止位置

当前已经完成：

- 创建 PPO；
- 收集 144 条环境交互数据；
- 读取观测、动作、mask、reward、value、old log probability；
- 计算 return 和 advantage；
- 保存 CSV。

当前还没有做：

- `model.train()`；
- 更新网络参数；
- 比较更新前后的动作概率；
- 判断 PPO 哪里出了问题。

下一步如果继续，只执行一个动作：

```python
RUN_UPDATE = True
```

然后查看 PPO 第一次更新产生的原始训练变量，包括 `policy_gradient_loss`、`value_loss`、`entropy_loss`、`approx_kl` 和 `clip_fraction`。执行前不预先解释结果。

