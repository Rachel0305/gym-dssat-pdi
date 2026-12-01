# YC WGEN / `.CLI` pilot 任务记录

## 当前阶段

001 已确认 YC 当前未使用 WGEN，训练期通过 `2004-2013` 历史 `.WTH` 年份抽样提供天气变化；YC 输入链路缺少 `.CLI`，且 PPO seed 与天气抽样 seed 尚未独立。

002 已确认：

- train = `2004-2013`
- validation = `2014-2023`
- 尚无已验证的独立 test 年份
- 当前不能直接启用 YC 专属 WGEN
- 现有 217YCA rain-window scenario bank 不能替代统计随机天气生成器

## 003_01 目标

只打通 YC 的 WGEN / `.CLI` 技术链路，不训练 PPO。

核心验收门槛：

1. `.CLI` 参数来源可信，只使用允许的训练期天气。
2. `weather_generation_seed` 与未来 `ppo_seed` 解耦。
3. 生成 3–5 个真正的新随机天气 realization。
4. 相同 seed 可复现，不同 seed 有可测差异。
5. 天气通过物理、格式和描述性统计 sanity check。
6. DSSAT/Gym-DSSAT 完成单季 smoke test。

只有全部通过才进入 `PASS_WGEN_READY`。

## 数据泄漏原则

当前 `2014-2023` 已被定义为 validation。不得因为缺少 test 而事后把已经用于模型选择的年份重新命名为“独立测试集”。003_01 将先调查是否存在真正未使用的额外真实年份；若没有，则如实记录 test 尚不可用。

## `.CLI` 原则

优先使用 DSSAT 官方 WeatherMan/WGEN 参数估计逻辑或当前安装中可验证的官方实现。禁止手工猜测参数、复制 Florida `.CLI`、或用 validation 年份拟合 YC 参数。

## 本轮不做

- 不训练 PPO。
- 不改 reward/action/observation。
- 不碰 LC、SY。
- 不处理 HL、FQ。
- 不覆盖 `055_00`。
- 不批量生成数百/数千套天气。

## 下一阶段

若 `PASS_WGEN_READY`，004 才进入 YC 天气增强规模设计和 PPO baseline-vs-augmented 对照；若 BLOCKED，则先只解决明确的最小阻塞项。
