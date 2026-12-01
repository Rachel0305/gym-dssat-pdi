# 040_16 SYA lowIC PPO 在线评估与 DSSAT 原始输出闭合审计

## 背景

040_15 发现：把 040_13 PPO ckpt25k 的同一套 I150/N240 措施写入静态 MZX 管理表后，部分年份无法复现 040_13 在线评估 daily CSV 的高产结果。

这说明在解释“PPO 频繁小施肥是否必要”之前，必须先确认一个更基础的问题：

> 040_13 在线评估中记录的 PPO action、daily observation 终值，是否能在同一次 DSSAT 原始输出 `Summary.OUT` / `MgmtEvent.OUT` 中闭合？

## 本任务问题

不训练模型，只重放 040_13 ckpt25k 的已保存模型，在差异最大的年份 2014 和 2017 上：

1. 在线 deterministic replay；
2. 保存 daily CSV；
3. 在同一次环境结束后 snapshot DSSAT 原始输出；
4. 比较：
   - online daily final `grnwt`
   - snapshot `Summary.OUT` 的 `HWAM`
   - online action 总量
   - snapshot `Summary.OUT` 的 `IRCM/NICM`
   - snapshot `MgmtEvent.OUT` 的真实执行日期和数量

## 固定边界

- 不训练 PPO/DQN。
- 不修改 reward。
- 不修改动作约束。
- 不修改 lowIC 输入。
- 只使用 040_13 checkpoint25k 模型。
- 只跑 SYA2014 和 SYA2017。
- 该任务只判断数据链路闭合性，不做农艺解释。

## 判定

- A：若 daily final 与 Summary HWAM 一致，且 action 总量与 Summary IRCM/NICM 一致，则 040_13 在线评估闭合；040_15 的静态差异应继续查静态 MZX 路径。
- B：若 daily final 与 Summary HWAM 不一致，则 040_13 在线评估 daily 不能单独作为 DSSAT 终值证据，必须重新设计评估保存/解析流程。
- C：若产量闭合但管理总量不闭合，则重点排查 action 到 DSSAT 的执行传输。

