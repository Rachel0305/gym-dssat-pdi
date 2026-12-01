# Codex 任务：028_03 —— 生成组会 Slide 2 的可视化成品
## 主题
`2. 坍缩是不是偶然 bug？——不是，但具有随机轨迹依赖`

## 任务目标
本任务不是再整理 CSV，也不是训练新实验。
请直接基于既有结果，生成 **可以直接放进 PPT** 的图、表、数字卡和一张版式预览图。

这一页要回答的核心问题只有一个：

> **PPO 的后期坍缩不是一次偶然的代码 bug。**
> **它在相同 checkpoint / 相同超参数下，不同 RNG continuation 会走向不同轨迹，因此具有随机轨迹依赖。**

请用图形把这件事讲清楚。

---

# 1. 数据边界与允许使用的来源

优先读取以下既有结果文件（只读）：

- `results/yc_ppo_s1_control_5complete_reproducibility.csv`
- `results/yc_ppo_s1_control_5complete_late_update_summary.csv`
- `results/yc_ppo_s1_control_rng5_checkpoint_validation.csv`

以及以下文档用于核对语义与最终数字：

- `docs/yc_ppo_original_seed1_multirng_control_reproducibility.md`
- `docs/yc_ppo_original_seed1_rng5_control_completion.md`

如果主 CSV 中缺少某些作图所需字段，可以 **只读** 补充读取：
- `results/` 下与 `yc_ppo_original_seed1_multirng_control_reproducibility` 对应的 checkpoint validation / summary CSV
- 或 `benchmark_results/022_yc_ppo_seed1_rng5_control_completion/` 与 `020_yc_ppo_seed1_multirng_control_screen/` 下的既有 validation 结果

但禁止：
1. 重新训练
2. 重跑 validation
3. 重跑 DSSAT
4. 改 PPO / DSSAT / reward / action / mask
5. 重新定义 collapse 判据

---

# 2. 这一页必须表达的结论

Slide 2 只讲下面三句话，不展开后续机制细节：

1. **同一个 75K checkpoint，从这里继续训练到 100K，结果不是唯一的。**
2. **5 条完整 continuation 中，1 条 full collapse，4 条 non-collapse。**
3. **因此：坍缩不是“偶然 bug”式的一次性错误，而是“低概率但真实存在”的随机轨迹依赖现象。**

请注意措辞：
- 不要写成“完全随机”
- 不要写成“完全必然”
- 应该写成：`stochastic trajectory dependence` / `RNG-dependent continuation outcome`

---

# 3. 主图：5 条 RNG continuation trajectory

请生成一张 **Slide 2 主图**，这是这一页最核心的图。

## 图的内容
展示 **同一个 PPO Original seed1 的 75K checkpoint**，在 5 条不同 RNG continuation 下，
从 **75K → 80K → 85K → 90K → 95K → 100K** 的 held-out mean yield 轨迹。

5 条轨迹分别是：
- RNG1
- RNG2
- RNG3
- RNG4
- RNG5

## 图形要求
- 横轴：checkpoint（75K, 80K, 85K, 90K, 95K, 100K）
- 纵轴：`Mean yield (kg ha^-1)`
- 5 条线全部画出
- `RNG2`（唯一 collapse 的轨迹）必须清楚突出
- 其余 4 条 non-collapse 轨迹可用另一套统一视觉编码
- 在 100K 端点附近直接标注：
  - `RNG2: collapse`
  - `RNG1/3/4/5: non-collapse`
- 起点 75K 应该在图上明确显示“同一起点”
- 可在图上加一句小注释：
  - `Same 75K weights, same hyperparameters, different RNG continuation only`

## 图形风格
- 简洁、适合组会
- 不要过密网格
- 不要 3D / 阴影 / 花哨背景
- 不要红绿对撞
- 100K endpoint marker 稍大
- 纵轴范围要能清楚显示 5348–8205 区间
- 不要误导性截断
- 主标题：
  - `Continuation from the same 75K checkpoint can diverge`
- 副标题：
  - `YC PPO Original seed1, held-out validation (2014–2023)`

## 输出
- `figures/slide2_rng_continuation_trajectory.png`
- `figures/slide2_rng_continuation_trajectory.svg`

PNG 300 dpi，适合直接插入 PPT。

---

# 4. 右侧数字卡：这一页最关键的 4 个数字

请生成一个可直接插入 PPT 的 summary visual，不是 CSV。

数字全部必须从结果文件中读取并核验，不允许手填。

建议放这 4 个数字：

1. `1 / 5`
   `full collapse`

2. `4 / 5`
   `non-collapse`

3. `0.20`
   `collapse rate`

4. `5348–8205`
   `100K yield range (kg ha^-1)`

## 额外要求
- 如果 CSV 中能直接算出 100K mean / SD，也可在小字注释中补：
  - `100K mean = 7632.540`
  - `SD = 1276.936`
- 但主数字仍以上面 4 个为主
- 页面逻辑应该一眼看懂

## 版式建议
做成 2×2 大数字卡：
- 大数字居中
- 小标签简短
- 不要 Excel 风
- 不要复杂边框
- 单位简洁

## 输出
- `figures/slide2_rng_key_numbers.png`
- `figures/slide2_rng_key_numbers.svg`

---

# 5. 小型 setup / design card：证明“不是换了别的东西”

请额外生成一张小表或小卡片，目的是帮助汇报时一句话讲清：
这 5 条 continuation 之间，**真正变化的只有 RNG continuation**。

## 需要明确列出的设置
请做成一个 2 列小表或极简 setup card：

左列字段（英文即可）：
- Source checkpoint
- Source model
- Train continuation budget
- Hyperparameters
- Validation years
- Changed factor
- Excluded case

右列内容：
- `75K`
- `PPO Original seed1`
- `+25K steps (75K -> 100K)`
- `same as source run`
- `2014–2023`
- `RNG continuation only`
- `RNG0 infrastructure-censored, not in denominator`

说明：
- 这张小卡的作用是告诉听众：不是我偷偷改了方法，而是故意只改了 RNG continuation。

## 输出
- `figures/slide2_rng_setup_card.png`
- `figures/slide2_rng_setup_card.svg`

---

# 6. 备用图：late-window approx_kl descriptive comparison

这张图不是 Slide 2 必须使用，但请顺手生成，供后面挑选。

## 目的
描述性展示：
- collapse 那条轨迹（RNG2）
- 非 collapse 轨迹（RNG1/3/4/5）

在 late windows 的 `approx_kl` 水平差异。

## 图形方案
推荐二选一（任选更清晰的一种）：
1. line plot：窗口为 x 轴（85–90K, 90–95K, 95–100K）
   - 一条线：RNG2
   - 一条线：non-collapse mean 或 median
2. grouped dot/bar plot：同样 3 个窗口比较

## 要求
- 明确标注这是 `descriptive only`
- 不要夸大因果
- 标题建议：
  - `Late-window approx_kl is elevated in the collapsed trajectory`
- 如果 `clip_fraction` 全部接近 0，可不画 clip，只画 `approx_kl`

## 输出
- `figures/slide2_rng_late_kl_descriptive.png`
- `figures/slide2_rng_late_kl_descriptive.svg`

---

# 7. 生成一张 16:9 的 Slide 2 layout mockup

不要生成 PPTX，只生成一个版式预览图，帮助我判断这一页怎么摆。

## 版式建议
- 16:9 画布
- 顶部标题：
  - `Collapse is not a one-off bug — it is RNG-dependent`
- 左侧约 68%：主图 `slide2_rng_continuation_trajectory`
- 右侧上方约 32%：`slide2_rng_key_numbers`
- 右侧下方：`slide2_rng_setup_card`
- 底部 takeaway 一句：
  - `From the same 75K checkpoint, 1 of 5 continuations collapsed while 4 remained stable.`

如果视觉空间允许，也可以在右下角放一个很小的 late-KL descriptive mini plot；
如果太挤，就不要塞。

## 输出
- `figures/slide2_layout_mockup.png`

---

# 8. 图内文案风格要求

图内尽量使用英文，避免中文字体乱码。
但生成的 markdown 报告请用中文。

图内推荐用语：
- `full collapse`
- `non-collapse`
- `same 75K checkpoint`
- `different RNG continuation`
- `held-out mean yield`
- `descriptive late-KL signal`

避免用语：
- `random bug`
- `proof of causality`
- `fully solved`

---

# 9. 技术要求

1. 使用 Python 生成图（优先 `matplotlib`）
2. 先创建 `figures/` 目录（若不存在）
3. 所有数字从现有 CSV 读取
4. 不允许硬编码最终结果数字
5. 若字段名与预期不一致，应先检查并适配，不能默默填错
6. 所有输出文件生成后，逐一核验：
   - 文件存在
   - 非空
   - PNG 可打开
   - SVG 可打开
7. 不生成完整 PPTX
8. 不新增实验
9. 不改写原始结果文件

---

# 10. 最终报告

生成：

`docs/presentation_yc_ppo_slide2_visual_assets.md`

报告必须包含：

1. 实际使用的数据文件清单
2. 主图文件路径
3. 数字卡文件路径
4. setup card 文件路径
5. late-KL 备用图路径
6. layout mockup 文件路径
7. 主图中 5 条轨迹的实际数值表
8. 100K collapse / non-collapse 计数与 collapse rate
9. 是否发现任何数据冲突
10. 推荐 Slide 2 最终组合（主图 + 右侧卡片 + 是否使用 late-KL 备用图）

最终状态写为：

`YC_PPO_SLIDE2_VISUAL_ASSETS_READY`

---

# 11. 任务边界

这次只做 **Slide 2 视觉资产生成**。
不要扩展到 Slide 3，不要继续机制分析，不要讨论 KL-GUARD。

只完成这一页：
**“坍缩是不是偶然 bug？——不是，但具有随机轨迹依赖”**
