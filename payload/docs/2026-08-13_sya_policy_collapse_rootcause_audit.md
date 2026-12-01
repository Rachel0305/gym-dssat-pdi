# SYA 训练后期策略塌缩原因审计（只读）

## 结论先行

现有 `all_action_collapse=true` 不能单独解释为“整条动作轨迹完全相同”。旧闸门的
`cross-year action signature` 只把每个年份的非零 `(I, N)` 动作对集合排序后比较，
没有包含 DAP 和动作顺序。因而它会把“动作种类相同、时间不同”也标成同一 signature。

补充的 DAP-aware 审计显示：

| run/checkpoint | 旧 pair-set distinct | 完整 DAP+动作事件 distinct | 结论 |
|---|---:|---:|---|
| seed1/070 25K | 1 | 8 | 不是完整轨迹塌缩 |
| seed1/070 50K | 1 | 8 | 不是完整轨迹塌缩 |
| seed1/070 75K | 1 | 1 | 时序也相同 |
| seed1/070 100K | 2 | 10 | 跨年时序有差异 |
| seed3/076 25K | 1 | 1 | 完整事件轨迹相同 |
| seed3/076 50K | 1 | 1 | 完整事件轨迹相同 |
| seed3/076 75K | 1 | 7 | 不是完整轨迹塌缩 |
| seed3/076 100K | 1 | 1 | 完整事件轨迹相同 |

所以，seed3 在 25K、50K、100K 的“跨年不适应”证据较强，但 75K 的旧 gate 是
过严/过粗的混合指标；seed1 的 25K、50K 也不应被称为完整轨迹塌缩。

## 证据分解

### 1. 动作掩码是最强的结构性嫌疑

在 seed3/076 100K 的 1,381 条日记录中，`mask_valid_action_count=1` 有 1,321 条
（95.7%）；剩余只有 20 条为 2 个、30 条为 4 个、10 条为 16 个有效动作。对应的
固定事件轨迹为 `DAP1 I45/N80 → DAP8 N120 → DAP9 I30 → DAP15 N40 → DAP16 I30
→ DAP23 I30 → DAP30 I15`。这说明在大多数决策日，策略并不是在 16 个动作中自由
选择，而是在约束后只剩一个合法动作；确定性 argmax 很容易形成固定的资源消耗路径。

seed1/070 100K 的 `mask_valid_action_count=1` 比例为 467/1,381（33.8%），明显低于
seed3，且其完整时序在十个年份中全部不同。这与 seed3 更容易出现跨年固定轨迹相吻合。

### 2. 不是“完全没有动作熵”，而是跨年状态响应不足

seed3/076 的非零动作对熵（按单个年份的事件频数计算）在 25K/50K/75K/100K 分别为
1.79/1.84/1.92/2.13 bit；每年仍有 5–7 个非零事件。因此不能把问题简化成
“策略只输出一个动作”或“模型文件损坏”。真正的问题是相同的事件时序被复制到多个
天气年份，说明策略对年份/天气差异的响应不足，或者这些差异在确定性决策中被掩码与
奖励偏好压平。

### 3. PPO 更新在后期变得非常保守

seed3 TensorBoard 的最后记录为：`entropy_loss=-0.0471`、`approx_kl=4e-6`、
`clip_fraction=0`；约 25K 时 entropy loss 仍为 `-0.1239`，约 50K 降到
`-0.0495`。这表示后期策略分布已经明显变尖/收窄，而每轮更新几乎没有被 PPO clip
约束触发。它支持“学习后期探索不足、策略停在固定解附近”的解释，但不等于证明
只有 entropy coefficient 一个原因。

### 4. 不是训练年份严重失衡

seed3 的 2005–2013 训练年份 reset 次数为 66–89 次，虽有差异但没有单一年份垄断
采样。因此“某几个训练年份被过度采样”不是首要解释。

### 5. 奖励与长时段信用分配会放大固定策略倾向

当前 canonical 配置使用 `gamma=1`、`n_steps=144`、终端产量项，同时即时资源成本和
胁迫缓解项每步都在起作用。加上 `season_cumulative_irrigation/N` 软上限、DAP窗口、
最小间隔和 daily cap，策略很容易先学到一条稳定、低风险的资源消耗模板；若天气差异
对即时奖励的边际影响小于资源成本，后期 PPO 会把这条模板的概率进一步集中。

## 当前可下的因果判断

按证据强度排序：

1. **高可信**：动作掩码在 seed3 后期极度收缩，直接降低了可探索动作空间，是固定跨年
   轨迹的主要结构性因素。
2. **中高可信**：后期 entropy 下降、KL 接近零、clip fraction 为零，表明 PPO 更新趋于
   保守，放大了早期形成的模板。
3. **中等可信**：奖励的即时成本/胁迫项与终端产量信用分配共同鼓励稳定模板；需要做
   单因素奖励审计才能分离。
4. **当前不支持**：输入损坏、DSSAT 传输错误或训练年严重失衡。所有传输 mismatch 为
   0，年份 reset 也没有极端偏置。

## 对后续实验的含义

- 不能直接把当前旧 gate 的 `signature=1` 写成“整个策略完全塌缩”；论文中应改称
  “跨年非零动作集合缺乏差异”，并同时报告 DAP-aware 完整事件 signature。
- 任何结构/超参数改动前，应先固定同一掩码和 reward，加入 `mask_valid_action_count`
  分布、DAP-aware signature、entropy/KL/clip 曲线三类诊断。
- 首个低成本因果实验应是**只改变动作掩码约束**（例如保留动作格但不让大多数日期退化
  为单一合法动作，其他条件完全不变），先做 2K smoke；不要同时改 observation、reward、
  forecast 或网络结构。
- 如果掩码单因素不能恢复跨年时序差异，再做 entropy coefficient 或学习率的单因素
  2K 对照；未通过 2K 机制闸门不得跑 25K/100K。

## 可复现产物

- 精细审计脚本：`src/audit_077_sya_policy_signature_refinement.py`
- 明细：`benchmark_results/077_00_sya_policy_signature_refinement/sya_policy_signature_detail.csv`
- 汇总：`benchmark_results/077_00_sya_policy_signature_refinement/sya_policy_signature_summary.csv`
- JSON：`benchmark_results/077_00_sya_policy_signature_refinement/sya_policy_signature_refinement.json`

本审计只读取既有 daily CSV 和 TensorBoard 事件文件，没有重新训练、没有修改冻结结果。
