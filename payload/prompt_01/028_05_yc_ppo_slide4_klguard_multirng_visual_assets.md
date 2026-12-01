# YC PPO Slide 4 visual assets generation
## 主题：第二次干预：fixed KL guard 在 5 条 RNG continuation 上是否整体有希望？

请基于**已有结果**生成第 4 张组会 PPT 所需的图表和数字表。  
**不要训练、不要重跑 validation、不要重跑 DSSAT、不要修改 PPO/DSSAT 逻辑、不要制作最终组会 PPT。**  
本任务只做：**整理既有结果 -> 生成可直接放入 PPT 的图表素材 + 配套数字表 + 审计记录**。

---

## 1. 任务目标

第 4 张 PPT 要回答的问题是：

> 在 `PPO Original seed1` 这条线上，针对同一个 `75K checkpoint`，做 5 条不同 `RNG continuation` 的 paired validation 后，`fixed KL-GUARD` 是否相对于 `CONTROL` 显示出**整体有希望**的效果？

本页想表达的主结论是：

1. `CONTROL collapse = 1/5`
2. `KL-GUARD collapse = 0/5`
3. `RNG2` 从原本 `full collapse` 被拉回 `non-collapse / partial degradation`
4. 其余 `RNG1/3/4/5` 的 `100K Δyield` 都接近 0，未见 `material harm`
5. 因此本页结论应表达为：  
   **`KL_GUARD_MULTIRNG_PROMISING`**  
   但必须明确：  
   **RNG2 是 partial rescue，不是 fully restored。**

---

## 2. 数据来源范围（只允许读取既有结果）

请只读取与 `024` 任务及其直接相关结果文件，不新增实验。

优先使用以下已有结果与报告（如路径存在则直接读取；如文件名有轻微差异，可在同目录定位）：

- `docs/yc_ppo_original_seed1_5rng_klguard_paired_validation.md`
- `results/` 下由该任务生成的：
  - `pairwise`
  - `late-update`
  - `group summary`
  - `decision`
  - `checkpoint validation`
  - `training metrics`

如果确有必要用于核对 `RNG2` 的细节，可只读引用：
- `docs/yc_ppo_original_seed1_rng2_kl_guard_rescue.md`

但**本页主分析必须以 024 的 5-RNG paired validation 为准**。

---

## 3. 强约束

1. **不训练**
2. **不重跑 validation / DSSAT**
3. **不修改任何正式代码**
4. **不做新的统计口径发明**
5. **不把 “0/5 collapse” 表述为完全解决**
6. **必须保留“RNG2 是 partial degradation / partial rescue”的限定**
7. 图表必须是**可直接用于 PPT 的成品图**，而不是原始 CSV
8. 同时输出配套 CSV，便于人工复核
9. 在 `docs/` 写一份审计说明
10. 按项目约定，保留一个 `backup-only` PPT 资产包，但**明确标注不是最终组会 PPT**

---

## 4. 必须生成的图表资产

### Figure 1（本页主图，必须）
生成一个**paired 100K outcome plot**，推荐使用 dumbbell / connected scatter 形式：

#### 图意
对 `RNG1` 到 `RNG5`，逐个展示：
- `CONTROL 100K mean yield`
- `KL-GUARD 100K mean yield`
- 同一个 RNG 内两点用线连接
- 在图上标出 `Δyield = KL-GUARD - CONTROL`

#### 设计要求
1. 横轴：`RNG1` ~ `RNG5`
2. 纵轴：`100K mean yield (kg ha^-1)`
3. 每个 RNG 两个点：
   - `CONTROL`
   - `KL-GUARD`
4. 连接线清楚显示“同一个 RNG 配对”
5. `RNG2` 必须视觉上单独强调，因为这是主要 rescue case
6. 图上或旁边必须给出 5 个 `Δyield`：
   - `RNG1  -3.572`
   - `RNG2 +2124.202`
   - `RNG3  +0.070`
   - `RNG4  +0.151`
   - `RNG5  -1.935`
   （若从原始结果重新读出后仅有极小舍入差异，以结果文件为准）
7. 对 `RNG2` 标注：
   - `full collapse -> non-collapse`
   - `partial rescue, not full restoration`
8. 图标题建议：
   - `Fixed KL-GUARD improves the known collapse trajectory while leaving other RNG continuations nearly unchanged`
   或更简洁的版本
9. 图下注明：
   - `PPO Original seed1`
   - `same 75K checkpoint`
   - `five paired RNG continuations`
   - `held-out validation 2014–2023`

---

### Figure 2（本页右侧或下方 summary cards，必须）
生成一个 **summary cards panel**，用于 PPT 右侧放 4 个关键数字卡片。

#### 至少包含以下 4 张卡
1. `1 / 5`
   - `CONTROL full collapse`
2. `0 / 5`
   - `KL-GUARD full collapse`
3. `+2,124.202`
   - `RNG2 rescue at 100K (kg ha^-1)`
4. `0 / 5`
   - `material harm`

#### 备注
- 第 4 张卡请以 024 任务判定口径为准  
- 若原始文件中 material harm 是 “RNG1/3/4/5 = 0”，请规范写成：
  - `material harm: 0 / 5`
  并在审计说明中解释口径

---

### Figure 3（辅助图，建议生成）
生成一个 **checkpoint trajectory plot**，展示 5 条 paired continuation 的整体形状，但尽量不要太乱。

#### 推荐做法（二选一，优先 A）
**A. 分组均值轨迹图**
- 横轴：`75K, 80K, 85K, 90K, 95K, 100K`
- 两条主线：
  - `CONTROL mean across RNG1–5`
  - `KL-GUARD mean across RNG1–5`
- 同时用浅色细线或注释突出 `RNG2` 单条轨迹
- 目标：表达 “整体上 guard 没伤害，且主要差异来自 RNG2 rescue”

**B. 小 multiples**
- 每个 RNG 一个小面板
- 每个面板画 CONTROL vs KL-GUARD 的 checkpoint yield trajectory
- 共 5 个小面板

如果 A 图太容易遮蔽个体差异，就改用 B。  
但请优先考虑**适合 PPT 一页展示**的可读性。

---

### Figure 4（机制支持图，可放备份页或主页小图，建议生成）
生成一个 **late-window approx_kl comparison plot**。

#### 图意
比较 `CONTROL` 与 `KL-GUARD` 在 late windows 的 `approx_kl` 指标，作为描述性支持证据。

#### 设计要求
1. 横轴：`85–90K`, `90–95K`, `95–100K`
2. 纵轴：`approx_kl`（mean 或 median 依 024 主报告口径）
3. 至少要能表达：
   - `late-window approx_kl` 在 `RNG1/2/3/5` 降低
   - `RNG4` 未降低
   - 因此这是**描述性证据，不是统一定律**
4. 图上必须写明：
   - `descriptive only`
   - `not causal`
5. 若做聚合图，必须在 caption/副标题写清楚：
   - `mean/median results are not fully consistent across RNGs`
6. 若聚合图不好看，也可改为：
   - `RNG2 CONTROL vs KL-GUARD late-window approx_kl`
   外加一句说明 5-RNG group result

---

## 5. 必须生成的数据表（CSV）

请至少输出以下 CSV 到 `results/`：

1. `presentation_yc_ppo_slide4_multirng_paired_100k.csv`
   - 每行一个 RNG
   - 字段至少包括：
     - `rng_id`
     - `control_100k_yield`
     - `klguard_100k_yield`
     - `delta_yield`
     - `control_collapse_flag`
     - `klguard_collapse_flag`
     - `material_harm_flag`

2. `presentation_yc_ppo_slide4_multirng_summary.csv`
   - 聚合数字表
   - 至少包含：
     - `control_collapse_count`
     - `klguard_collapse_count`
     - `material_harm_count`
     - `rng2_delta_yield`
     - `mean_delta_yield`
     - `median_delta_yield`

3. `presentation_yc_ppo_slide4_checkpoint_trajectories.csv`
   - 每个 RNG × checkpoint × treatment 的 mean yield
   - 用于 Figure 3

4. `presentation_yc_ppo_slide4_late_kl_summary.csv`
   - late-window approx_kl 的整理结果
   - 字段包含：
     - `rng_id`
     - `window`
     - `treatment`
     - `approx_kl_mean`
     - `approx_kl_median`
   - 若部分字段原始结果没有，则只保留真实存在字段，不伪造

5. `presentation_yc_ppo_slide4_key_numbers.csv`
   - 给 PPT 手工排版用的简洁数字表
   - 每行一个 key message / key number

---

## 6. 必须生成的图片文件

请把最终可用图片输出到一个清晰目录，例如：

- `results/presentation_assets/slide4/`

至少输出：

1. `slide4_multirng_paired_100k.png`
2. `slide4_multirng_summary_cards.png`
3. `slide4_multirng_checkpoint_trajectories.png`
4. `slide4_multirng_late_approx_kl.png`

如果同时导出 `.svg` 更好，也请保留：
- 同名 `.svg`

要求：
- 分辨率适合 PPT
- 字号足够大
- 不要过度拥挤
- 颜色/标注风格尽量和 slide1、slide2、slide3 的资产一致

---

## 7. 文案与表达约束（非常重要）

图表标题、注释、caption 必须严格遵守以下表达边界：

### 可以说
- `KL-GUARD reduced full-collapse count from 1/5 to 0/5`
- `RNG2 was substantially rescued`
- `other four continuations changed only minimally`
- `overall result is promising`
- `partial rescue`
- `descriptive evidence`
- `no material harm detected`

### 不可以说
- `KL-GUARD solved collapse`
- `KL-GUARD universally works`
- `KL-GUARD proves causality`
- `KL-GUARD fully restores the policy`
- `all RNGs improved`

### 必须明确保留
- `RNG2 remains partial degradation relative to the ~8200 plateau`
- `approx_kl evidence is descriptive only`
- `this page is seed1 multirng paired validation, not cross-seed generalization`

---

## 8. 建议的第 4 页讲述结构（写入审计 md 供人工参考）

请在审计 md 里给出一个简短建议，说明这页 PPT 可以怎么讲。建议结构：

1. 上一页在单条已知 collapse 轨迹（RNG2）上看到 fixed KL-GUARD 能部分救回
2. 这一页进一步问：这个效果是否只是一条轨迹上的偶然？
3. 因此在同一个 `75K checkpoint` 上，做 `5` 条 paired RNG continuations
4. 结果：
   - `CONTROL 1/5 collapse`
   - `KL-GUARD 0/5 collapse`
   - `RNG2 +2124 kg ha^-1`
   - 其余 4 条近乎不变，未见 material harm
5. 结论：
   - `KL_GUARD_MULTIRNG_PROMISING`
   - 但不是 fully solved
   - 下一步自然问题是：**它能否跨 seed 泛化？**

---

## 9. 记录与归档要求

请按项目规范生成：

### docs/
- `docs/presentation_yc_ppo_slide4_multirng_assets_audit.md`

内容至少包括：
1. 数据来源
2. 是否只读既有结果
3. 生成了哪些 CSV
4. 生成了哪些图片
5. 关键数字核对
6. 本页推荐结论
7. 不应过度解读的点

### PPT 备份
按项目约定，生成一个**仅供归档**的单页或少量页 PPT：
- `docs/presentation_yc_ppo_slide4_multirng_assets_backup_only.pptx`

必须在首页或文件说明中明确写：
- `BACKUP ONLY`
- `NOT the final group-meeting deck`

### GitHub 备份
按组内约定备份关键新文件到 GitHub。  
如果当前环境无法实际 push，请在 md 里明确记录：
- 已准备待备份文件列表
- 哪些文件应被提交

---

## 10. 最终输出要求

任务完成后，请只报告：

1. 是否完成：`YES/NO`
2. 是否使用了任何新训练/新验证：必须为 `NO`
3. 生成的图片文件路径
4. 生成的 CSV 文件路径
5. 审计 md 路径
6. 备份 PPT 路径
7. 本页一句话结论（建议）：
   - `Fixed KL-GUARD is promising in seed1 multirng paired validation: it reduced full collapse from 1/5 to 0/5, mainly by rescuing RNG2, with no material harm in the other continuations.`