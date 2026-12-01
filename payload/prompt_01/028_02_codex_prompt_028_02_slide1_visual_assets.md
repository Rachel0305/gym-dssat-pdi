# Codex 任务：028_02 —— 直接生成组会 Slide 1 可放进 PPT 的图和表

目标：不要再只输出 CSV。直接用 028_01 已生成的 CSV 生成可插入 PPT 的成品图表和一张 16:9 版式预览。只做可视化，不训练、不重跑验证、不改 PPO/DSSAT。

读取：
- results/presentation_yc_ppo_6run_checkpoint_trajectories.csv
- results/presentation_yc_ppo_6run_run_summary.csv
- results/presentation_yc_ppo_6run_slide1_key_numbers.csv
- results/presentation_yc_ppo_6run_best_vs_final.csv

Slide 1 核心信息：
PPO can learn a high-yield policy — and lose it later.
也就是：PPO 不是学不会，而是学会以后可能又丢掉。

## 1. 主图：6-run checkpoint trajectory

画 6 条历史 PPO run：
- Original_s0/s1/s2
- Augmented_s0/s1/s2

横轴：25K / 50K / 75K / 100K
纵轴：Mean yield (kg ha^-1)

要求：
- 加 Expert baseline 水平虚线，数值必须从 slide1_key_numbers CSV 读取，不能手填。
- 6 条线全部显示。
- 100K endpoint marker 稍大。
- learned-then-lost 的 run 在 100K 附近加简短标注 `learned -> lost`。
- Original 与 Augmented 用两套不同但协调的视觉编码；同组 seed 用 marker/线型/深浅区分。
- 不要红绿配对，不要 3D，不要渐变，不要密集网格。
- y 轴完整容纳最低约 5300 到 Expert 约 8200，并留边距；不要用误导性截断。
- 标题：`PPO can learn a high-yield policy — and lose it later`
- 副标题：`YC held-out validation, 2014–2023`
- 图要适合直接插入 PPT。

输出：
- figures/slide1_ppo_6run_checkpoint_trajectory.png
- figures/slide1_ppo_6run_checkpoint_trajectory.svg

PNG 300 dpi，宽高比约 1.7–1.9。

## 2. 右侧数字卡：直接输出成品视觉，不是表格 CSV

从 key numbers CSV 读取并核验以下 4 项：
- 5 / 6 : runs ever reached >= 8000 kg ha^-1
- 2 / 6 : runs still >= 8000 at 100K
- 3 / 6 : learned then lost
- Expert : 8200.555 kg ha^-1

不要硬编码上面的示例数值；以 CSV 实际值为准。

做成一个简洁的 2×2 大数字卡：
- 大数字
- 小说明
- 不要 Excel 风
- 不要密集边框
- 适合放在主图右侧

输出：
- figures/slide1_ppo_key_numbers.png
- figures/slide1_ppo_key_numbers.svg

## 3. 备用图：Best checkpoint -> 100K

用 best-vs-final CSV 生成 dumbbell 或 slope plot：
- 每个 run 一行
- 左点 = best_yield_kg_ha
- 右点 = final_100k_yield_kg_ha
- 用线连接
- learned-then-lost 的下降要一眼明显
- 标题：`Best observed checkpoint vs final 100K model`

输出：
- figures/slide1_ppo_best_vs_final.png
- figures/slide1_ppo_best_vs_final.svg

## 4. 生成一张 16:9 Slide 1 layout mockup

不要生成 PPTX，只生成版式预览 PNG。

版式：
- 顶部：标题
  `PPO learns high-yield policies, but may lose them during continued training`
- 左侧约 72%：主折线图
- 右侧约 28%：2×2 数字卡
- 底部 takeaway：
  `5/6 runs reached >=8000 kg ha^-1 at least once, but only 2/6 retained it at 100K.`
  其中数字必须根据 CSV 实际值动态生成。

输出：
- figures/slide1_layout_mockup.png

## 5. 技术要求

- 使用 Python + matplotlib（或项目已有稳定绘图库）
- 先创建 figures/（如不存在）
- 所有科学数值只能从 CSV 读取
- 不修改原始 CSV
- 如果字段名不同，先检查并适配
- 所有输出完成后检查文件存在且非空
- PNG 300 dpi（mockup 180–220 dpi 即可）
- SVG 可正常打开
- 中文字体不稳定时，图内文字统一用英文，不能乱码
- 不生成完整 PPT
- 不做新的机制分析

## 6. 报告

生成：
docs/presentation_yc_ppo_slide1_visual_assets.md

报告必须列出：
1. 主图路径
2. 数字卡路径
3. best-vs-final 备用图路径
4. layout mockup 路径
5. 主图实际使用的 6 条 trajectory 数值
6. Expert baseline 数值
7. 推荐 Slide 1 最终组合
8. 是否发现数据冲突

最终状态：
`YC_PPO_SLIDE1_VISUAL_ASSETS_READY`
