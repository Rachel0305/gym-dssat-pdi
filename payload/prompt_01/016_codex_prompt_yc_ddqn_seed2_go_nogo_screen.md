# Codex 任务：YC Double DQN Seed2 0–50K 生死筛查
## 目的：决定 DQN 是否继续保留为主线候选

## 0. 决策背景

当前算法路线需要尽快二选一：

- PPO：多次曾进入约 8200 kg/ha 的高产 basin，但存在 seed sensitivity / 后期策略退化；
- DQN：formal 3-seed 100K 最终普遍偏低，仅 seed2@25K 明确达到约 8203 kg/ha，随后 50K 降到约 4384 kg/ha。

因此本轮不给 DQN 无限调试机会，只做一次**最小稳定化筛查**：

> **只把 Vanilla DQN 改成 Double DQN，只跑 seed2 到 50K。**

如果这一步不能明显缓解 seed2 的 25K→50K collapse：

> **DQN 分支停止，不再继续投入算力，后续转回 PPO 主线。**

本轮是 DQN 的 go / no-go screen，不是新一轮超参数探索。

---

# 1. 唯一允许修改

只允许：

```text
double_dqn = false -> true
```

除此之外所有科学契约必须与 formal YC DQN seed2 完全一致：

```text
site / years / IC / cultivar
observation
action mapping
reward
mask
physical constraints
network architecture
optimizer
learning rate
gamma
batch size
buffer size
learning starts
train freq
gradient steps
target update interval
epsilon schedule
weight decay
grad clip
seed
training-year sampling
validation protocol
```

---

# 2. 固定配置

```text
site = YC / YCA
seed = 2

train years = 2004–2013
validation years = 2014–2023

max_env_steps = 50000
checkpoints = [25000, 50000]

raw 22D observation

actions:
I = [0,15,30,45]
N = [0,40,80,120]
16 joint actions

network = [256,256,256]
lr = 1e-5
gamma = 0.99
batch_size = 1024
replay_buffer_size = 100000
learning_starts = 1024
train_freq = 4
gradient_steps = 1
target_update_interval = 120
epsilon = 1.0 -> 0.0 linearly over 100000 env steps
weight_decay = 0.001
grad_clip = 10
Huber / smooth_l1
uniform replay
CPU
```

注意：

> 虽然本轮只训练到 50K，但 epsilon schedule 仍保持原 formal 的“1.0→0.0 over 100K”，因此 25K≈0.75，50K≈0.50。

不得把 schedule 改成 50K 内衰减完。

---

# 3. Config parity gate

训练前自动比较：

```text
formal vanilla seed2 config
vs
DDQN screen config
```

输出：

```text
results/yc_ddqn_seed2_0_50k_config_parity.csv
```

要求：

- 除 `double_dqn` 外，其余科学参数全部 PASS；
- 若有任何其他差异：

```text
DDQN_SCREEN_CONFIG_PARITY_FAILED
```

立即停止。

---

# 4. Double DQN target correctness gate

必须确认实现为：

```text
a* = argmax_a Q_online(s', a) over legal next actions
target = r + gamma * Q_target(s', a*)
```

同时满足：

```text
dynamic next-action mask
invalid next actions excluded from argmax
terminal transition no bootstrap
fallback behavior unchanged
```

输出：

```text
results/yc_ddqn_seed2_target_logic_test.csv
```

若 target 逻辑不正确，立即停止。

---

# 5. 正式筛查训练

只训练：

```text
seed2
0 -> 50K
```

保存：

```text
25K checkpoint
50K checkpoint
```

记录：

```text
invalid action count
fallback count
training loss
mean chosen Q
mean target Q
epsilon
```

不要：

```text
跑 seed0/seed1
跑 75K/100K
中途调参
根据结果重启另一套配置
```

---

# 6. Validation

对：

```text
25K
50K
```

分别在：

```text
2014–2023
```

做 deterministic masked-greedy validation：

```text
epsilon = 0
```

输出：

```text
mean yield
sd yield
mean I
mean N
mean PFP_N
mean WP_ET
invalid action
fallback
```

生成：

```text
results/yc_ddqn_seed2_25k_50k_validation.csv
```

---

# 7. 与 Vanilla seed2 正面对照

固定 Vanilla baseline：

```text
Vanilla seed2 @25K:
yield = 8203.451 kg/ha
I = 210.0
N = 192.0

Vanilla seed2 @50K:
yield = 4384.488 kg/ha
I = 214.5
N = 0.0
```

计算：

```text
DDQN_25K_yield
DDQN_50K_yield
DDQN_drop_25K_to_50K

Vanilla_drop_25K_to_50K = -3818.963 kg/ha
```

并比较：

```text
N at 25K
N at 50K
yield retention ratio = 50K_yield / 25K_yield
```

---

# 8. Primary go / no-go criterion

本轮只做路线筛查，不追求复杂统计。

## GO：DQN 保留主线候选资格

只有当以下两点同时满足：

```text
1. DDQN seed2 @25K 能达到高产 basin：
   held-out mean yield >= 7500 kg/ha

2. DDQN 25K -> 50K 没有发生 Vanilla 那种大幅 collapse：
   50K held-out mean yield >= 7000 kg/ha
```

如果同时满足：

```text
DQN_ROUTE_GO
```

含义：

> Double DQN 明显缓解了 seed2 的 learned-policy degradation，值得再进入最小跨-seed正式验证。

---

## NO-GO：停止 DQN 分支

只要出现以下任一情况：

```text
- 25K 本身没有进入高产 basin（<7500）
- 或 50K 又掉到 <7000
- 或 N 再次在 50K 接近/等于 0，并伴随明显 yield collapse
```

则：

```text
DQN_ROUTE_NO_GO
```

含义：

> Double DQN 未能在最小筛查中解决 seed2 的核心退化问题；停止 DQN 主线，不再继续调参或扩 seed，转回 PPO。

---

# 9. 辅助描述，但不得改变 go/no-go gate

可补充报告：

```text
25K vs 50K yield change
25K vs 50K N change
I change
PFP_N
WP_ET
```

但不得因为某个效率指标漂亮，就覆盖主 gate。

主 gate 只围绕：

```text
是否进入高产 basin
是否能在50K保住
```

---

# 10. 输出

至少：

```text
docs/yc_ddqn_seed2_0_50k_go_nogo_screen.md

results/yc_ddqn_seed2_0_50k_config_parity.csv
results/yc_ddqn_seed2_target_logic_test.csv
results/yc_ddqn_seed2_25k_50k_validation.csv
results/yc_ddqn_seed2_vs_vanilla_screen.csv
```

---

# 11. 最终报告必须非常简短地回答

1. DDQN seed2 @25K 是否进入高产 basin？
2. DDQN seed2 @50K 是否保住高产策略？
3. 25K→50K 的 yield drop 是多少？
4. 50K 是否再次出现 zero/near-zero N collapse？
5. 最终路线判决：

```text
DQN_ROUTE_GO
```

或

```text
DQN_ROUTE_NO_GO
```

---

# 12. 硬停止规则

如果：

```text
DQN_ROUTE_NO_GO
```

则不要自动建议：

```text
调 epsilon
调 target update
调 buffer
改 network
换 Rainbow
换 dueling
换 PER
再跑 seed0/seed1
```

直接停止 DQN 分支。

如果：

```text
DQN_ROUTE_GO
```

也不要自动继续训练；只报告结果，等待下一步决定。

最终状态：

```text
YC_DDQN_SEED2_GO_NOGO_SCREEN_COMPLETE
```
