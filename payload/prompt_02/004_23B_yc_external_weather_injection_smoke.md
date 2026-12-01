# 004_23B YC external measured-weather injection loop smoke

## 目标

用一份已有、可追溯的 YC observed-weather `.WTH` 验证 Gym-DSSAT 的 measured-weather 注入链：`random_weather=False`、FileX `WTHER=M`、通过 `auxiliary_file_paths` 复制天气文件，并比较 runtime 每日 `RAIN/SRAD/TMAX/TMIN` 与输入文件。

本任务仅是 I/O smoke，不是天气增强或农业表现实验。

## 输入与样本选择

- 固定使用已有 YC 2004 historical-weather run 的 rendered FileX 和其 renderer 对应的 observed WTH；选择依据是路径和 provenance 可追溯，不依据天气极端性。
- 核验并记录源 `.WTH`、FileX、WSTA、PDATE、SDATE、calendar year、SHA256。
- 核验 FileX 第一 treatment 的 WSTA 对应 `CNYC0401.WTH`，且 `WTHER=M`。
- 不改原始 FileX/WTH；只把 FileX 复制到本任务独立输入目录。

## 执行

1. Gym-DSSAT `auxiliary_file_paths` 传入源 WTH、CUL、SOL；`random_weather=False`，`evaluation=True`，只启动一个 episode。
2. env 构造后、episode 推进前，在 runtime 临时目录核验并复制实际 `CNYC0401.WTH`；记录文件清单、大小、SHA256。
3. 使用固定 no-op：`amir=0`、`anfer=0`。采集 PDI state 的 YRDOY、DAP、天气值、done 状态。runtime 临时目录清理前再次核验 WTH。
   - Gym-DSSAT 构造函数本身已启动 runtime 并取得首状态；从 `raw._state` 开始采集并推进，不要再调用 `raw.reset()`。旧版 `DssatPdi.reset()` 会先把尚未 done 的构造期 episode 用 no-op 推到结束，可能额外启动一条轨迹。
4. 以 runtime YRDOY 为首选日期键；若不可用，只有在 state 给出 DOY 或可由已记录的 FileX 日期上下文严格映射时才比较。不得搜索偏移量以最大化匹配。
5. 对所有 runtime 日逐日与输入 `.WTH` 对齐，计算重叠日数和四变量最大绝对差。仅允许最多 `1e-5` 的浮点容差，并须解释为 PDI/DSSAT 浮点表示差异。
6. 输出 `decision.json` 和中文报告。单次 smoke 不做第二次重复运行；重复性记为 `NOT_TESTED`。

## 保护边界

- 禁止 PPO、checkpoint、WGEN、synthetic weather、block bootstrap、扩 pool、重训、canonical runtime/config 修改、旧结果覆盖、commit/push。
- episode 可能推进 crop process；全部 crop/yield/stress 输出仅为 `NON_SCIENTIFIC_RUNTIME_SIDE_EFFECT`，不得用于农业解释。
- 如 source/runtime WTH byte hash 不同，或逐日天气不匹配，停止并报告，不得继续 augmentation pilot。

## 结论门槛

只有 `wth_copy_status=BYTE_IDENTICAL` 且 `daily_weather_match_status` 为 `EXACT_MATCH` 或有充分解释的 `NUMERIC_MATCH_WITH_TOLERANCE`，才可推荐 `EXTERNAL_AUGMENTATION_PILOT`。否则按实际证据推荐 `FIX_INJECTION_PATH` 或 `STOP_INSUFFICIENT`。
