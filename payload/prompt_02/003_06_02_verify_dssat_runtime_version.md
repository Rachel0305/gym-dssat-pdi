# 003_06_02：确认 Gym-DSSAT 实际 DSSAT runtime、版本与 WGEN/WeatherMan 能力

## 一、任务背景

当前项目正在进行 YC（禹城）Gym-DSSAT / PPO 随机天气增强实验。

当前研究路线已经确定：

```text
2004–2013 weather reconstruction
        ↓
frozen WGEN fitting candidate ✅
        ↓
identify actual DSSAT runtime/version   ← CURRENT TASK
        ↓
verify actual CLI/WGEN generation path
        ↓
CNYC.CLI
        ↓
WGEN random weather pilot
        ↓
DSSAT smoke test
        ↓
formal PPO weather-augmentation experiment
```

当前已经冻结的天气数据：

```text
results/yc_weather_gapfill_finalize/yc_wgen_fitting_weather_2004_2013.csv
```

该文件当前 SHA256：

```text
4B8FFE9E881D0A0743921B78B9C0E0EBFB1D2D645C5AA9737948B2B088ED7B34
```

天气数据重建阶段已经完成。

本任务**不得重新修改、重建或评价该 candidate**。

此前 `003_06_01` 无法确认 DSSAT / WeatherMan，是因为 `AGENTS.md` 限制了 Codex 对项目目录之外路径的访问。

因此：

```text
BLOCKED_TOOL_PATH_ACCESS
```

只能解释为：

```text
未获得权限探测某些外部路径
```

不能解释为：

```text
WeatherMan 未安装
```

用户记忆中 Gym-DSSAT 所使用的 DSSAT 版本可能是：

```text
DSSAT 4.8.0
```

但本任务必须通过当前实际 runtime 的证据确认，不允许直接把用户记忆当作最终结论。

---

# 二、本任务目标

本轮只进行 **runtime / version / capability audit**。

需要回答以下核心问题：

1. 当前项目实际使用的 `gym_dssat_pdi` 版本是什么？
2. Gym-DSSAT 当前实际在哪一层运行？
3. Gym-DSSAT 实际调用的 DSSAT executable 是什么？
4. DSSAT executable 的实际路径是什么？
5. 当前 DSSAT 的版本是否可以可靠确认？
6. 当前实际 runtime 中是否存在 WeatherMan？
7. 当前实际 runtime 中是否存在 WGEN / `.CLI` 生成相关工具或能力？
8. 如果不存在 WeatherMan，是否意味着：

   * Linux runtime 本身有其他 WGEN/CLI 生成接口；
   * 还是 `.CLI` 必须通过其他 DSSAT 工具或 Windows WeatherMan 生成？
9. 下一步生成 train-only `CNYC.CLI` 最合理的技术路线是什么？

本任务只需要**识别和记录现状**。

不要实际生成 `CNYC.CLI`。

---

# 三、优先从“项目实际 runtime”出发检查

不要再次从 Windows `PATH` 或猜测的 DSSAT 安装目录开始。

应优先根据当前项目实际执行 Gym-DSSAT 的方式确认 runtime。

可能的结构例如：

```text
Windows
↓
WSL2 / Linux
↓
Docker
↓
Gym-DSSAT
↓
DSSAT runtime
```

但以上只是可能结构。

必须根据当前 repository、Docker 配置、运行脚本、package configuration 或实际可执行环境确认。

请检查当前项目中实际用于运行 Gym-DSSAT 的：

```text
Dockerfile
docker-compose files
environment setup
shell scripts
Python configuration
gym_dssat_pdi package metadata
DSSAT executable configuration
runtime paths
```

如果项目实际没有使用 Docker，则如实记录。

---

# 四、确认 `gym_dssat_pdi` 版本

请通过实际环境/package metadata 确认：

```text
gym_dssat_pdi_version
```

例如可使用当前环境允许的方法，包括但不限于：

```bash
pip show gym-dssat-pdi
pip show gym_dssat_pdi
pip list
python -c "import gym_dssat_pdi; ..."
```

具体命令根据实际 package 情况调整。

不能只因为旧实验记录写过：

```text
0.0.5
```

就直接复制结论。

需要留下当前 runtime 的实际证据。

---

# 五、找到 Gym-DSSAT 实际调用的 DSSAT executable

需要确认：

```text
dssat_executable
dssat_executable_path
```

优先从项目真实配置、源码调用链、环境变量或 runtime 中确认。

不要仅通过：

```text
find /
```

进行无目标的系统级扫描。

优先回答：

> Gym-DSSAT 在真正执行一次 DSSAT simulation 时，到底调用哪个 executable？

可能出现的名称例如：

```text
dscsm048
dscsm048.exe
```

但不要预设名称。

找到后记录：

```text
filename
absolute/actual runtime path
调用它的代码位置或配置位置
```

---

# 六、确认 DSSAT 版本

重点确认：

```text
dssat_version
```

用户记忆中可能是：

```text
4.8.0
```

但必须找到实际证据。

证据优先级建议如下：

## 6.1 强证据

例如：

```text
DSSAT runtime/version output
DSSAT simulation output header
installation/package metadata
Docker image/build metadata
official version file
runtime documentation included with installation
```

## 6.2 辅助证据

例如 executable 名：

```text
dscsm048
```

可以作为辅助证据，但不能单独将：

```text
048
```

直接解释为完整：

```text
4.8.0
```

除非项目或 DSSAT metadata 有进一步支持。

最终请区分：

```text
CONFIRMED
SUPPORTED_BUT_NOT_FULLY_CONFIRMED
UNKNOWN
```

例如：

```text
dssat_version: 4.8.0
dssat_version_status: CONFIRMED
```

或者：

```text
dssat_version: 4.8.x
dssat_version_status: SUPPORTED_BUT_NOT_FULLY_CONFIRMED
```

不要为了得到确定答案而猜测。

---

# 七、检查 WeatherMan

需要回答：

```text
weatherman_status
```

只检查当前**实际可访问的 Gym-DSSAT/DSSAT runtime**。

可能结果包括：

```text
FOUND
NOT_FOUND_IN_CURRENT_RUNTIME
UNKNOWN_DUE_TO_ACCESS_RESTRICTION
```

注意：

```text
NOT_FOUND_IN_CURRENT_RUNTIME
```

和：

```text
NOT_INSTALLED_ANYWHERE
```

不是同一个结论。

如果 Linux/Docker runtime 中没有 WeatherMan，只能说明：

> 当前 Gym-DSSAT runtime 中没有发现 WeatherMan。

不能自动推出：

> 用户电脑中绝对没有 WeatherMan。

如果 WeatherMan 本身是 Windows GUI utility，而当前 DSSAT runtime 是 Linux 版本，也请明确记录这一事实及其对后续流程的意义。

---

# 八、检查 WGEN / `.CLI` generation capability

这是本轮最重要的能力检查之一。

请检查当前 DSSAT runtime 中是否存在：

```text
WGEN
weather generator
CLI reader
CLI generator
weather utilities
WeatherMan-related utilities
```

需要区分两个概念：

## 8.1 使用 `.CLI` 生成随机天气

即：

```text
existing .CLI
↓
DSSAT/WGEN
↓
synthetic weather
```

## 8.2 从历史天气拟合 / 创建 `.CLI`

即：

```text
historical daily weather
↓
parameter fitting
↓
.CLI
```

这两个能力不是同一件事。

请分别回答：

```text
wgen_weather_generation_capability:
cli_generation_capability:
```

不能因为 DSSAT 能读取 `.CLI` 并使用 WGEN，就自动认为当前 runtime 能从 historical weather 生成新的 `.CLI`。

---

# 九、检查现有项目中是否已有 `.CLI` 示例或调用逻辑

允许检查 repository 内部已有：

```text
*.CLI
*.cli
```

以及代码中与：

```text
CLI
WGEN
random_weather
weather_generator
```

有关的逻辑。

目的只是回答：

1. Gym-DSSAT 如何使用 `.CLI`？
2. `.CLI` 文件预期放在哪里？
3. 当前代码什么时候启用 WGEN？
4. `random_weather=true` 后具体调用什么？
5. 是否已有其他站点 `.CLI` 可作为**格式参考**？

重要：

其他站点 `.CLI`：

```text
只能作为格式 / runtime behavior 参考
```

绝对不能：

```text
改名成 YC CLI
复制其 climate parameters
用于替代 YC train-only CLI
```

---

# 十、权限限制处理

必须继续遵守当前 `AGENTS.md`。

如果某项信息因为权限限制无法访问，请明确记录：

```text
UNKNOWN_DUE_TO_ACCESS_RESTRICTION
```

并说明：

```text
what was attempted
what path/resource was inaccessible
what evidence is therefore unavailable
```

禁止把：

```text
无法访问
```

写成：

```text
不存在
```

---

# 十一、本任务禁止执行的操作

本任务是纯 audit。

禁止：

1. 修改：

```text
results/yc_weather_gapfill_finalize/yc_wgen_fitting_weather_2004_2013.csv
```

2. 重新计算或重建 2004–2013 weather candidate；
3. 使用 2014–2023 validation weather 拟合任何 climate parameter；
4. 创建或猜测 `CNYC.CLI`；
5. 从其他站点复制 `.CLI` 参数；
6. 修改 `random_weather`；
7. 修改 PPO reward；
8. 修改 action space；
9. 修改 observation space；
10. 运行正式 PPO training；
11. 修改 LC；
12. 修改 SY；
13. 修改 HL；
14. 修改 FQ；
15. 删除已有 baseline code；
16. 为得到想要的版本号而根据文件名猜测；
17. 绕过 `AGENTS.md`；
18. `git push`。

---

# 十二、建议保存的证据

如当前环境允许，请将必要证据保存到：

```text
results/yc_wgen_cli_pilot/003_06_02/
```

建议包括：

```text
runtime_environment.txt
gym_dssat_pdi_version.txt
dssat_executable_info.txt
dssat_version_evidence.txt
weatherman_wgen_capability.txt
cli_usage_search.txt
```

具体文件名可以根据实际情况调整，但应保持英文小写加下划线。

只保存必要的文字证据。

不要复制大体积 runtime、Docker image 或 DSSAT installation。

---

# 十三、最终报告

请生成中文 Markdown 报告：

```text
docs/yc_dssat_runtime_version_audit.md
```

如果该文件已经存在且属于其他阶段，不要覆盖，应使用合适的新文件名，例如：

```text
docs/2026-09-24_yc_dssat_runtime_version_audit.md
```

报告正文使用中文。

以下保持英文原样：

```text
path
filename
variable name
package name
command
field name
CLI
WTH
WGEN
WeatherMan
Docker
DSSAT
Gym-DSSAT
```

报告至少包含：

```text
1. task scope
2. runtime architecture
3. gym_dssat_pdi version
4. actual DSSAT executable
5. DSSAT version evidence
6. WeatherMan status
7. WGEN weather generation capability
8. CLI generation capability
9. current Gym-DSSAT CLI/WGEN integration
10. remaining unknowns
11. recommended next technical step
12. files changed
13. git status
```

---

# 十四、PPT 任务记录

按照项目要求，同时生成一份中文 PPT 任务记录并保存到：

```text
docs/
```

文件名保持英文小写加下划线，例如：

```text
docs/yc_dssat_runtime_version_audit.pptx
```

PPT 只记录本轮 audit：

```text
研究背景
当前 blocker
runtime architecture
DSSAT executable
DSSAT version evidence
WeatherMan/WGEN/CLI capability
remaining unknowns
next step
```

不要在 PPT 中扩展到 PPO 正式实验结果。

---

# 十五、Git 与备份

完成后：

1. 检查 `git diff`；
2. 只提交本任务产生或明确修改的文件；
3. 创建 local git commit；
4. commit message 可使用：

```text
chore: verify YC DSSAT runtime and WGEN capability
```

5. 按项目规范准备关键文件的 GitHub 备份；
6. **当前不得执行 `git push`，除非用户明确授权。**

如果由于“必须备份到 GitHub”与“禁止未经批准 push”之间存在冲突：

```text
以禁止未经用户批准 git push 为最高优先级
```

应在报告中记录：

```text
GitHub backup pending explicit user approval
```

不得自行 push。

---

# 十六、最终终端必须返回的摘要

任务完成后，请在终端最后明确输出以下结构，不要只让我去读报告：

```text
=== YC DSSAT RUNTIME AUDIT SUMMARY ===

gym_dssat_pdi_version:
runtime_type:
runtime_architecture:

dssat_executable:
dssat_executable_path:

dssat_version:
dssat_version_status:
dssat_version_evidence:

weatherman_status:

wgen_weather_generation_capability:
cli_generation_capability:

gym_dssat_random_weather_integration:

remaining_unknowns:

recommended_next_step:

weather_candidate_modified: NO
ppo_modified: NO
other_sites_modified: NO

report_md:
report_pptx:
results_directory:

git_commit:
git_push: NO
github_backup_status:
```

其中：

```text
dssat_version_status
```

只能填写合理的状态，例如：

```text
CONFIRMED
SUPPORTED_BUT_NOT_FULLY_CONFIRMED
UNKNOWN
```

如果 WeatherMan 或某项能力无法确认，应使用：

```text
UNKNOWN_DUE_TO_ACCESS_RESTRICTION
```

不得猜测。

---

# 十七、完成标准

只有满足以下条件，本任务才算完成：

1. 明确当前实际 Gym-DSSAT runtime；
2. 明确 `gym_dssat_pdi` 实际版本；
3. 找到 Gym-DSSAT 实际 DSSAT executable 或明确说明为什么无法定位；
4. 给出 DSSAT version 的证据等级；
5. 区分：

   * WeatherMan 是否存在；
   * WGEN 是否能够使用 `.CLI`；
   * 当前 runtime 是否能够**生成新的 `.CLI`**；
6. 没有修改 frozen weather candidate；
7. 没有提前生成 `CNYC.CLI`；
8. 没有修改 PPO；
9. 没有修改其他站点；
10. 生成 Markdown + PPT 任务记录；
11. 完成 local git commit；
12. 未经用户批准不执行 `git push`。
