# 106_00 FQ weather-sensitivity audit

目的：判断 FQ PPO 的“跨年份动作几乎相同”究竟是因为验证年份天气没有差异、动作被安全 mask 强制固定，还是模型面对真实变化的当前观测仍然没有改变动作。

执行范围：

- 只读加载现有 FQ `seed=1, checkpoint=2000` 和 `seed=0, checkpoint=10000` 模型；逐年验证 2014--2023。
- 不训练、不修改旧脚本、不运行五情景 replay，不把本次 DSSAT 环境回放当作新的论文性能结果。
- 在与原训练一致的 originIC、16 格动作、无天气预报、无 external-N、DSSAT 自动灌溉安全包装下，记录模型实际输入向量、当前天气字段、动作 mask 和确定性动作。

预注册判定：

1. 至少两个当前天气字段在跨年同一 DAP 有真实变化；
2. 至少三个 DAP 组存在天气变化，且合法动作不止一个；
3. 在这些非强制组中，动作仍有至少三个组跨年保持不变。

若三项同时满足，才允许下一步另建隔离的“当前天气四字段追加到 observation”的 seed=1 2K smoke；否则停止，不擅自改 observation 或启动长训练。天气追加仅限当日 rain/srad/tmax/tmin，不引入 future forecast，避免混淆天气预报问题。
