# 104_00 YC 阶段化灌溉可行域 mask 2K smoke

目标：检验 YC 的后期低灌溉塌缩是否可由保留关键生育期灌溉容量来缓解。

唯一约束改动：DAP<=30 的累计灌溉不超过90 mm，DAP<=60 的累计灌溉不超过150 mm；其余 native DSSAT、动作格、观测、PPO、奖励和输入不变。使用 lowIC、无 external-N、无天气预报。

只运行 2K（1K/2K checkpoint）。严格审计 daily、off-grid、request→safe、raw→safe、safe→DSSAT、DAP1 后动作和跨年 signature。失败则禁止长训练。由于该 mask 只作用于 PPO，后续若要做论文五情景比较，必须把相同的管理可行域应用到所有情景或明确标为方法探索，不能直接当作公平主结果。
