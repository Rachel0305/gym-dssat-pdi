# 138_00 SY rolling forecast 首次启动记录

首次 smoke 在环境构造阶段停止，未进入 DSSAT 轨迹、训练或 replay。隔离 runner 的 `copy_weather_to_rendered_dir` 钩子错误地返回了 provenance 字典，而 DSSAT 需要 rendered WTH 路径，因而报：`AttributeError: 'dict' object has no attribute 'exists'`。

处理方式：不覆盖首次输出根；修正钩子为“记录 provenance 后返回 rendered WTH 路径”，并在新的 `..._rerun1` 输出根重新执行 dry-run 和 smoke。修正后的 smoke 和完整 18 条轨迹均通过，详见 `docs/2026-08-16_sya_rolling7d_aligned_weather_forecast_execution.md`。
