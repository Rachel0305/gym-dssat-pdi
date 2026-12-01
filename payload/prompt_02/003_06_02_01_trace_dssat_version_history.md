# 003_06_02_01：追溯仓库历史中的 DSSAT 4.8.0 / 4.8.5 版本证据

## 一、任务背景

当前 YC 随机天气增强项目已经完成：

```text
2004–2013 weather reconstruction
        ↓
frozen WGEN fitting candidate ✅
        ↓
003_06_02 runtime/version audit
```

`003_06_02` 已确认：

* 当前项目历史上通过 Docker/Linux runtime 调用 Gym-DSSAT；
* 项目配置的 DSSAT launcher 为：

```text
/opt/dssat_pdi/run_dssat
```

* 但由于 `AGENTS.md` 限制，当前无法直接访问 container/runtime 外部路径，因此当前 DSSAT executable 与版本仍未实时确认；
* 当前 `gym_dssat_pdi` package version 与 DSSAT 本体版本必须严格区分。

用户具有较强的历史记忆：

> 主 Gym-DSSAT 环境长期使用的是 DSSAT 4.8.0；曾为了比较 DSSAT 4.8.0 与 DSSAT 4.8.5 的模拟结果差异，在另一台电脑上安装 DSSAT 4.8.x/4.8.5 环境进行过对照。

这一记忆目前只能作为：

```text
strong historical recollection
```

不能直接作为：

```text
CONFIRMED
```

因此本子任务只追溯 repository 和 Git history 中已经存在的历史证据，寻找 DSSAT 4.8.0 / 4.8.5 的明确记录。

---

# 二、本任务核心目标

需要回答以下问题：

1. repository 当前文件中是否存在 DSSAT `4.8.0` 的明确版本记录？
2. 是否存在 DSSAT `4.8.5` 的明确版本记录？
3. 是否存在用户此前做过：

   * DSSAT 4.8.0 vs 4.8.5；
   * 不同 DSSAT version simulation comparison；
   * 不同电脑 / runtime 对照；
     的实验记录？
4. 是否存在 DSSAT output header、log、script、path、README、prompt、commit message 等可以证明历史 DSSAT version 的证据？
5. 能否把历史版本记录与当前使用的：

```text
/opt/dssat_pdi/run_dssat
```

运行链建立联系？
6. 最终需要区分：

* 历史版本已确认；
* 当前活动 runtime 版本已确认；
* 两者之间是否能够证明连续性。

---

# 三、搜索范围

本任务只搜索 repository 当前内容及 Git history。

不得访问 repository 外路径。

优先搜索：

```text
docs/
results/
src/
prompts/
references/
scripts/
README*
*.md
*.txt
*.json
*.yaml
*.yml
*.log
*.out
*.csv
```

以及 Git history。

如果 repository 中还有其他明显相关目录，也可以搜索，但不要扩大到项目外文件系统。

---

# 四、必须搜索的关键词

至少搜索以下 exact / approximate terms：

```text
4.8.0
4.8.5
DSSAT 4.8
DSSAT4.8
DSSAT48
DSSAT480
DSSAT485
dscsm048
dscsm048.exe
run_dssat
DSSAT version
DSSAT Version
version 4.8
```

还应搜索与版本对照可能有关的：

```text
4.8.0 vs 4.8.5
4.8 vs 4.8.5
version comparison
版本对照
版本比较
不同版本
另一台电脑
second computer
simulation difference
result difference
```

不要只做 literal grep。

如果发现相关上下文，应继续追踪相邻文件、commit 和路径。

---

# 五、Git history 检查

请检查 Git history 中：

```text
commit messages
historical file contents
deleted files
renamed files
previous versions of docs/results/scripts
```

重点寻找：

```text
DSSAT 4.8.0
DSSAT 4.8.5
dscsm048
run_dssat
version comparison
```

如果某个当前已删除的历史文件中存在明确版本证据，也应记录。

但：

1. 不恢复文件到工作区；
2. 不修改历史；
3. 不 checkout 到其他 commit；
4. 不 reset；
5. 不 rebase。

只进行只读 Git inspection。

---

# 六、证据等级

所有发现必须分类，不允许把弱证据写成确定结论。

使用以下等级：

## A. `DIRECT_VERSION_EVIDENCE`

例如：

```text
DSSAT Version 4.8.0
DSSAT 4.8.0
Version 4.8.5
```

出现在：

```text
simulation output header
official runtime log
installation record
explicit experimental record
```

这类证据可以直接支持历史版本判断。

---

## B. `STRONG_INDIRECT_EVIDENCE`

例如：

```text
dscsm048
DSSAT480
DSSAT48
```

并且上下文清楚表明它属于某次实际 DSSAT run。

但不能仅凭：

```text
048
```

直接推出：

```text
4.8.0
```

除非还有其他 supporting evidence。

---

## C. `USER_OR_DOCUMENT_RECOLLECTION`

例如旧 prompt 或人工记录写：

```text
我们当时使用 DSSAT 4.8.0
```

但没有 runtime/output supporting evidence。

这可以支持历史叙述，但不能提升成 runtime verification。

---

## D. `AMBIGUOUS`

上下文无法确认是：

```text
DSSAT version
gym_dssat_pdi version
文件编号
experiment id
```

则必须标记 ambiguous。

---

# 七、特别防止版本体系混淆

必须严格区分：

```text
gym_dssat_pdi 0.0.5
gym_dssat_pdi 0.0.9
```

与：

```text
DSSAT 4.8.0
DSSAT 4.8.5
```

禁止把：

```text
gym_dssat_pdi_version
```

当成：

```text
dssat_version
```

报告中应单独设置两个字段。

---

# 八、需要特别寻找的证据

如果存在，请优先寻找：

1. DSSAT simulation output 顶部 header；
2. `.OUT` / log 中 version 信息；
3. batch/script 中 executable 路径；
4. Docker command 中 DSSAT path；
5. README / installation note；
6. 与另一台电脑有关的说明；
7. 不同 DSSAT version 输出对比表；
8. 用户此前为了验证版本差异产生的：

   * yield comparison；
   * phenology comparison；
   * output diff；
   * calibration difference；
9. 任何包含：

```text
4.8.0
4.8.5
```

且明确指向 DSSAT 本体的记录。

---

# 九、如果找到历史 4.8.0 证据

如果确认 repository 历史中存在明确：

```text
DSSAT 4.8.0
```

请进一步检查：

1. 该记录对应什么时间；
2. 对应哪个 site / experiment；
3. 是否使用 Gym-DSSAT；
4. 是否使用：

```text
/opt/dssat_pdi/run_dssat
```

5. 是否来自同一个 Docker/Linux workflow；
6. 是否足以支持：

```text
historical Gym-DSSAT runtime used DSSAT 4.8.0
```

注意：

即使历史使用 4.8.0，也不能自动写成：

```text
current active runtime = DSSAT 4.8.0
```

除非 repository 中存在能证明 runtime 未变化的直接证据。

---

# 十、如果找到 4.8.5 对照记录

如果找到用户曾经使用 DSSAT 4.8.5 的证据，请回答：

```text
purpose:
machine/runtime:
date/context:
compared_against:
what_outputs_were_compared:
conclusion_if_recorded:
```

不要重新解释或推导实验结果。

只报告 repository 实际留下的历史内容。

---

# 十一、本任务禁止事项

本任务只做历史 evidence tracing。

禁止：

1. 修改 frozen YC weather candidate；
2. 修改 `.WTH`；
3. 创建 `CNYC.CLI`；
4. 修改 `.CLI`；
5. 运行 WeatherMan；
6. 运行 WGEN；
7. 运行 DSSAT simulation；
8. 运行 PPO；
9. 修改 PPO；
10. 修改其他站点；
11. 修改 Docker/container；
12. 安装任何 package；
13. 访问 repository 外路径；
14. 根据用户记忆直接宣布当前 runtime 是 DSSAT 4.8.0；
15. 根据 `dscsm048` 单独宣布完整版本为 4.8.0；
16. `git push`。

---

# 十二、结果保存

请将搜索证据保存到：

```text
results/yc_wgen_cli_pilot/003_06_02_01/
```

建议至少生成：

```text
dssat_version_search_current_tree.txt
dssat_version_search_git_history.txt
dssat_version_evidence_summary.json
```

如果找到关键历史文件或 commit，不复制大文件，只记录：

```text
path
commit hash
date
matched text
context
evidence level
interpretation
```

---

# 十三、Markdown 报告

生成中文报告：

```text
docs/yc_dssat_version_history_trace.md
```

报告至少包含：

```text
1. task scope
2. searched terms
3. current-tree findings
4. Git-history findings
5. DSSAT 4.8.0 evidence
6. DSSAT 4.8.5 evidence
7. historical comparison evidence
8. relationship to /opt/dssat_pdi/run_dssat
9. evidence grading
10. what is historically confirmed
11. what remains unknown for current runtime
12. implications for next step
13. files changed
14. git status
```

正文使用中文。

以下保持英文：

```text
path
filename
commit
variable
field
DSSAT
Gym-DSSAT
Docker
WGEN
CLI
runtime
```

---

# 十四、PPT 任务记录

同时生成中文 PPT：

```text
docs/yc_dssat_version_history_trace.pptx
```

建议 4–6 页，至少包括：

```text
1. 为什么追溯版本历史
2. repository / Git 搜索方法
3. DSSAT 4.8.0 evidence
4. DSSAT 4.8.5 / version comparison evidence
5. historical version vs current runtime
6. next step
```

不得把未确认内容写成已确认事实。

---

# 十五、Git 与 GitHub 备份

完成后：

1. 检查 `git diff`；
2. 只 stage 本任务产生的文件；
3. local git commit；
4. commit message：

```text
chore: trace DSSAT version history
```

5. 按项目规范记录 GitHub backup 状态；
6. **未经用户明确批准不得执行 `git push`**。

如果无法完成 GitHub backup，应记录：

```text
GitHub backup pending explicit user approval
```

---

# 十六、最终终端摘要

任务结束后必须直接返回：

```text
=== DSSAT VERSION HISTORY TRACE SUMMARY ===

historical_dssat_4_8_0_status:
historical_dssat_4_8_0_evidence:

historical_dssat_4_8_5_status:
historical_dssat_4_8_5_evidence:

version_comparison_record_found:
version_comparison_context:

historical_gym_dssat_runtime_version:
historical_runtime_evidence_level:

relationship_to_run_dssat:

current_active_runtime_version:
current_active_runtime_status:

can_user_recollection_be_supported:
remaining_unknowns:

recommended_next_step:

weather_candidate_modified: NO
cli_generated: NO
dssat_simulation_run: NO
ppo_modified: NO
other_sites_modified: NO

report_md:
report_pptx:
results_directory:

git_commit:
git_push: NO
github_backup_status:
```

其中状态应使用：

```text
CONFIRMED
SUPPORTED
NOT_FOUND
AMBIGUOUS
UNKNOWN
```

必要时补充：

```text
DIRECT_VERSION_EVIDENCE
STRONG_INDIRECT_EVIDENCE
USER_OR_DOCUMENT_RECOLLECTION
```

---

# 十七、完成标准

只有满足以下条件才算完成：

1. 搜索 current repository tree；
2. 搜索 Git history；
3. 明确区分 `gym_dssat_pdi` 与 DSSAT 本体版本；
4. 单独判断 DSSAT 4.8.0 evidence；
5. 单独判断 DSSAT 4.8.5 evidence；
6. 检查是否存在历史 version comparison；
7. 检查历史版本是否能与 `/opt/dssat_pdi/run_dssat` 建立联系；
8. 明确区分 historical runtime 与 current active runtime；
9. 不修改任何实验输入、模型或训练代码；
10. 生成中文 Markdown + PPT；
11. 保存 evidence summary；
12. local git commit；
13. 未经用户批准不执行 `git push`。
