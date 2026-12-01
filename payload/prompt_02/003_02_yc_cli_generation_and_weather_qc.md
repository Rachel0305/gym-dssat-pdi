# 003_02 — YC train-only `.CLI` 生成、WSTA 映射核验与 WGEN 天气质量验证

## 背景

前置任务 `003_01_yc_wgen_cli_pilot.md` 已完成，当前结论为 `BLOCKED_WGEN_NOT_READY`。已确认：

- YC 当前训练天气为 `2004–2013` 的历史 `.WTH` 年份抽样；
- validation 为 `2014–2023`；
- 当前没有已验证的独立 test 年份；`2000–2003` 只能视为候选，不能宣称为独立 test；
- `gym_dssat_pdi==0.0.5`；
- 当前训练链路 `random_weather=false`，没有使用 WGEN；
- YC lowIC 输入目录当前没有可信、train-only 的 `.CLI`；
- 发现过旧 `CNYC.CLI`，但其统计窗口包含 2014 年，且来源年份不完整，因此不得用于本轮 train-only WGEN；
- 2004 年历史天气 QC 显示全年降雨量约 `67.4 mm`、最长连续无雨 `257 d`。这不是格式错误，但在用于估计 WGEN 参数前必须核实其数据完整性与来源含义；
- 当前尚未验证实际 FileX 的 `WSTA` 与未来 YC `.CLI` / weather station ID 的映射；
- 计划的 `weather_generation_seed` 为 `101–105`，尚未执行；
- PPO 本轮不得启动。

本任务的核心目标不是“尽快造出天气”，而是**把 YC 的 train-only WGEN 链路做对并留下完整证据**。

---

## 本轮唯一研究目标

只针对 YC：

> **验证 WSTA 映射和 2004–2013 训练天气完整性；在来源可追踪的前提下，仅使用 2004–2013 训练年份建立 YC 专属 `.CLI`；随后用 WGEN 生成/捕获 3–5 套新的随机天气 realization，验证 seed 复现、天气差异、统计合理性与 DSSAT 单季可运行性。**

本轮结束时只能给出以下之一：

- `PASS_WGEN_READY`
- `BLOCKED_WSTA_MAPPING`
- `BLOCKED_WEATHER_INTEGRITY`
- `BLOCKED_CLI_GENERATION`
- `BLOCKED_CLI_PROVENANCE`
- `BLOCKED_WGEN_RUNTIME`
- `BLOCKED_WEATHER_QC`

禁止为了得到 `PASS_WGEN_READY` 而跳过任何 gate。

---

# 关键执行要求

## 1. 严格限定站点和文件范围

1. **只处理 YC / YCA。**
2. **不得修改 LC、SY。** 两站已经冻结。
3. **不得修改 HL、FQ。** 本轮也不处理它们。
4. 不修改现有 `055_00` 训练实验的生产配置和已有结果。
5. 不修改 PPO 网络、超参数、reward、action space、observation、训练步数或 baseline 逻辑。
6. 不启动正式 PPO 训练。
7. 不覆盖任何原始 `.WTH`、`.CLI`、FileX 或校准输入文件；所有诊断与新生成文件必须写到独立目录。
8. 开始前读取并遵守仓库根目录 `AGENTS.md` 及已有项目说明。

建议本轮结果目录：

```text
results/yc_cli_generation_and_weather_qc/
```

如果需要运行时输入副本，使用类似：

```text
results/yc_cli_generation_and_weather_qc/runtime_input/
```

不得直接把新 `.CLI` 写回冻结/生产输入目录。

---

## 2. Gate A：核验 YC FileX / WSTA 映射

必须先找到当前 YC PPO / DSSAT 真正使用的 FileX，确认：

1. FileX 中实际 `WSTA` 是什么；
2. 当前 2004–2013 `.WTH` 文件的 station code / filename prefix 是什么；
3. DSSAT / Gym-DSSAT 当前如何从 `WSTA` 定位 `.WTH` / `.CLI`；
4. `CNYC*.WTH`、未来 `CNYC.CLI` 与 FileX `WSTA` 是否一致；
5. 如果 experiment number、FileX template 或 runtime copy 会改变站点映射，也必须记录；
6. 用路径 + 行号/字段名给出证据，不允许只写“看起来一致”。

生成机器可读结果：

```text
results/yc_cli_generation_and_weather_qc/wsta_mapping.json
```

至少包含：

```json
{
  "site": "YC",
  "filex_path": "...",
  "experiment_number": "...",
  "wsta_in_filex": "...",
  "weather_file_prefix": "...",
  "expected_cli_name": "...",
  "mapping_verified": true,
  "evidence": ["path:line", "path:line"]
}
```

若无法验证，立即标记 `BLOCKED_WSTA_MAPPING`。不要生成 `.CLI` 后假设它能被正确读取。

---

## 3. Gate B：核验 2004–2013 训练天气完整性，重点复核 2004

### 3.1 对 10 个训练年份逐年检查

对 `2004–2013` 每个 `.WTH` 至少检查：

- 起止 DOY / 日期；
- 是否覆盖完整自然年，或文件实际只覆盖生长季；
- 每年记录数是否与 365/366 天逻辑一致；
- 是否存在缺失日、重复日；
- `RAIN`, `TMAX`, `TMIN`, `SRAD` 是否缺失或使用 sentinel；
- `RAIN >= 0`；
- `SRAD >= 0`；
- `TMAX >= TMIN`；
- 年降雨总量；
- 雨日数；
- 最长连续无雨天数；
- 月降雨量；
- 月平均 `TMAX/TMIN/SRAD`；
- 0 值是“真实 0”还是缺失/未记录被填成 0。

### 3.2 对 2004 年做来源追踪

2004 年当前统计值约为：

```text
annual_rain ≈ 67.4 mm
max_consecutive_dry_days ≈ 257 d
```

**不要先验判断它是错误，也不要先验判断它是真实极端干旱。** 必须追踪本地证据：

1. 该 `.WTH` 从哪里生成/清洗而来；
2. 仓库中是否存在清洗前日数据、中间数据、原始观测文件或生成脚本；
3. `.WTH` 与对应清洗日数据逐日是否一致；
4. 是否存在“只记录作物季、其余日填 0/缺失”的转换逻辑；
5. 是否有单位换算（例如 `cm ↔ mm`、累计值 ↔ 日值）风险；
6. Git 历史、脚本或文档中是否记录 2004 数据处理。

如果本地证据足以确认 2004 是完整、正确的观测记录，则允许保留。

如果确认 2004 是残缺/错误/人为补零，则：

- **不要擅自修复或删除**；
- 明确记录证据；
- 生成“建议排除/修复”的方案；
- 本轮 `.CLI` 生成必须暂停，返回 `BLOCKED_WEATHER_INTEGRITY`，等待后续专门处理。

如果无法判断，也不得继续假设它可用于 WGEN 参数估计；返回 `BLOCKED_WEATHER_INTEGRITY`。

输出：

```text
results/yc_cli_generation_and_weather_qc/train_weather_integrity.csv
results/yc_cli_generation_and_weather_qc/weather_2004_provenance.json
```

---

## 4. Test split 状态保持诚实，不重新包装

当前已知：

```text
train      = 2004–2013
validation = 2014–2023
independent_test_status = not_available_or_not_verified
```

要求：

1. 不把 `2000–2003` 直接改名为 test；
2. 可以检查 Git 历史、旧结果、配置和文档，判断它们过去是否参与过人工筛选或调参；
3. 若证据不足，继续保持 `not_available_or_not_verified`；
4. **test split 未解决不阻塞本轮天气生成技术验证**，但报告必须保留该限制。

输出：

```text
results/yc_cli_generation_and_weather_qc/test_split_status.json
```

---

## 5. Gate C：建立“仅训练期”的 YC `.CLI`

### 5.1 数据边界

`.CLI` 统计参数只能来自：

```text
YC 2004–2013
```

绝对禁止：

- 使用 `2014–2023` validation 数据；
- 使用候选 `2000–2003` 数据；
- 复用包含 2014 或其他 validation 年份的旧 `CNYC.CLI`；
- 使用 Florida 或其他站点 `.CLI` 改名；
- 通过手工猜测月平均值、Markov 参数、Gamma 参数拼凑 `.CLI`；
- 用网络上的其他站点数据替代 YC 训练数据。

### 5.2 优先使用 DSSAT 官方 WeatherMan / WGEN 参数流程

优先遵循 DSSAT 官方 WeatherMan 方法：

- WeatherMan 可从至少约 5–10 年逐日天气建立 climate data；
- `.CLI` 用于保存站点描述、月度 weather-generator coefficients、range check 等信息；
- WGEN 生成降水、TMAX、TMIN、SRAD；降雨发生采用一阶 Markov chain，雨量采用 Gamma distribution，并考虑 wet/dry 状态与温度/辐射关系。

参考：

```text
https://dssat.net/5165/
https://dssat.net/weather-module/
https://dssat.net/wp-content/uploads/2011/10/DSSAT-vol3.pdf
```

要求 Codex：

1. 在当前机器/仓库中查找可用 WeatherMan / DSSAT 安装、版本和调用方式；
2. 判断是否存在可靠的命令行/脚本化方式建立 `.CLI`；
3. 如果可以自动化，使用官方工具或经核实等价实现生成 train-only `.CLI`；
4. 如果 **WeatherMan GUI 是唯一可信路径**，不要通过猜测文件格式绕过它。应：
   - 准备好只含 2004–2013 的导入数据；
   - 输出一份精确的手动操作清单（菜单、输入文件、station ID、导出目标）；
   - 记录用户完成 GUI 操作后需要返回的文件；
   - 本轮状态标记为 `BLOCKED_CLI_GENERATION`，而不是伪造成功。
5. 若采用任何非 WeatherMan 的参数计算实现，必须证明其字段定义和算法与当前 DSSAT `.CLI` / WGEN 要求兼容，并记录代码来源、公式、版本；否则不允许采用。

### 5.3 `.CLI` provenance 必须完整

若成功生成，保存：

```text
results/yc_cli_generation_and_weather_qc/cli/CNYC.CLI
results/yc_cli_generation_and_weather_qc/cli/cli_provenance.json
```

`cli_provenance.json` 至少包含：

```json
{
  "site": "YC",
  "station_id": "CNYC",
  "input_years": [2004, 2005, 2006, 2007, 2008, 2009, 2010, 2011, 2012, 2013],
  "excluded_years": [2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023],
  "generator_tool": "...",
  "generator_version": "...",
  "generation_method": "...",
  "input_files": ["..."],
  "input_sha256": {"file": "hash"},
  "cli_sha256": "...",
  "created_at": "...",
  "wsta_mapping_verified": true
}
```

若 provenance 无法证明仅来自训练期，返回 `BLOCKED_CLI_PROVENANCE`。

---

## 6. Gate D：验证 WGEN seed contract

仅在 Gate A–C 全部通过后执行。

使用：

```text
weather_generation_seed = 101, 102, 103, 104, 105
```

**`weather_generation_seed` 必须与 `ppo_seed` 概念分离。** 本轮不训练 PPO，但要为下一阶段留下明确接口。

需要首先追踪 `gym_dssat_pdi==0.0.5` 的 `random_weather` / WGEN 实现：

1. 哪个 seed 实际控制 WGEN；
2. 它是否与年份抽样或 Gym 环境 RNG 共用；
3. 能否在不修改 PPO 算法的情况下单独指定/包装 `weather_generation_seed`；
4. 如果内部 WGEN 无法独立控制 seed，记录原因，并提出最小兼容方案；不要修改生产训练代码。

### 复现要求

对至少一个 seed（例如 `101`）重复两次：

```text
seed 101 run A
seed 101 run B
```

若能够导出/捕获完整逐日生成天气，则要求：

```text
SHA256(run A) == SHA256(run B)
```

对不同 seed：

```text
101 vs 102 vs 103 ...
```

要求完整逐日天气不能全部相同，并给出可量化差异。

如果 DSSAT 内部 WGEN 不直接导出 `.WTH`：

- 优先寻找 WeatherMan 的 external generation/export；或
- 从 DSSAT 可验证的逐日输出/临时文件/诊断接口捕获生成天气；
- 可以写小型诊断 wrapper，但不得修改生产 PPO 代码；
- 如果无法可靠捕获生成天气，就不要伪造 hash，明确报告限制。

输出：

```text
results/yc_cli_generation_and_weather_qc/seed_reproducibility.json
```

---

## 7. Gate E：生成/捕获 3–5 套真正的新 WGEN realization

只有在 `.CLI` 合格且 seed contract 可验证后进行。

目标不是大规模数据集，本轮只做 pilot：

```text
seed = 101–105
```

每套必须是：

- 由 YC train-only `.CLI` 驱动；
- 不等于简单复制某个历史年份；
- 不等于 217YCA deterministic rain-window scenario；
- 不通过手工乘系数/加噪声伪造；
- 可追踪 seed、输入 `.CLI` hash 和生成方式。

如果可导出 `.WTH`，保存到：

```text
results/yc_cli_generation_and_weather_qc/generated_weather/
```

建议 manifest：

```text
results/yc_cli_generation_and_weather_qc/weather_manifest.csv
```

字段至少包括：

```text
site
station_id
weather_generation_seed
source_cli
source_cli_sha256
generation_mode
weather_file_or_capture_path
weather_sha256
created_at
```

---

## 8. Gate F：天气质量 QC

对历史 `2004–2013` 和 3–5 套 pilot WGEN 天气使用同一套统计脚本。

### 8.1 基础物理/格式 gate

每套必须通过：

- 日期/DOY 连续；
- 无重复日；
- 必需变量无缺失；
- `RAIN >= 0`；
- `SRAD >= 0`；
- `TMAX >= TMIN`；
- 数值不是 sentinel / NaN / Inf；
- DSSAT weather format 可解析。

### 8.2 描述性统计比较

至少比较：

- 年/月降雨总量；
- 雨日数；
- 最长连续无雨天数；
- 最长连续有雨天数；
- 日降雨分布分位数；
- 月均 `TMAX`；
- 月均 `TMIN`；
- 月均 `SRAD`；
- `TMAX-TMIN`；
- wet-day vs dry-day 下的 `TMAX/TMIN/SRAD` 差异；
- 必要时计算历史范围/分位数与 pilot realization 的偏离。

本轮只有 3–5 套 pilot，因此**不要做“生成分布已经被充分验证”这种过度结论**。目标只是排除明显错误并证明生成链条可用。

不要因为某套天气超出历史 min/max 就自动删除；应先判断它是否来自合理随机分布。任何自动 rejection threshold 必须有明确依据。

输出：

```text
results/yc_cli_generation_and_weather_qc/weather_qc_summary.csv
results/yc_cli_generation_and_weather_qc/weather_qc_details/
```

如果出现明显物理错误、格式错误或生成器异常，返回 `BLOCKED_WEATHER_QC`。

---

## 9. Gate G：DSSAT 单季 smoke test

仅在前面 gates 通过后进行。

对至少 3 套 pilot WGEN 天气运行 YC 的完整单季 DSSAT smoke test：

```text
weather -> DSSAT initialization -> planting -> crop growth -> harvest/end
```

要求：

1. 不启动 PPO；
2. 使用 YC 当前已校准、既有的 crop/soil/management 设置副本；
3. 不覆盖生产输入；
4. 记录每套天气的 exit code、是否正常终止、模拟起止日期；
5. 记录至少：anthesis/maturity（若输出可得）、yield、seasonal irrigation/fertilizer（按固定管理 smoke 配置）、关键报错；
6. 检查明显异常值，但不要把“与历史不同”自动判为错误；
7. 保存完整 stdout/stderr 或 DSSAT error log。

输出：

```text
results/yc_cli_generation_and_weather_qc/dssat_smoke_summary.csv
results/yc_cli_generation_and_weather_qc/dssat_smoke_logs/
```

若 `.CLI` 能生成天气但 DSSAT 无法稳定完成 smoke，返回 `BLOCKED_WGEN_RUNTIME`。

---

## 10. 最终判定规则

只有同时满足以下条件，才允许结论为：

```text
PASS_WGEN_READY
```

必须全部满足：

1. YC FileX / `WSTA` 映射已验证；
2. 2004–2013 训练天气完整性已验证，尤其 2004 来源问题已解决；
3. `.CLI` 明确只由 2004–2013 训练天气建立；
4. `.CLI` provenance、工具版本、输入 hash、输出 hash 完整；
5. validation `2014–2023` 未参与 `.CLI` 参数估计；
6. weather seed contract 已验证；
7. 相同 seed 可复现；
8. 不同 seed 产生可测的天气差异；
9. 至少 3 套 pilot WGEN realization 通过基础天气 QC；
10. 至少 3 套能完成 DSSAT 单季 smoke；
11. 本轮未启动 PPO；
12. LC、SY、HL、FQ 均未被修改。

否则返回最具体的 `BLOCKED_*` 状态。

---

# 需要创建/更新的文件

## A. 主报告

```text
docs/yc_cli_generation_and_weather_qc.md
```

报告必须至少包含：

1. Executive summary；
2. WSTA mapping；
3. 2004–2013 weather integrity；
4. 2004 provenance investigation；
5. test split status；
6. `.CLI` generation method and provenance；
7. WGEN seed contract；
8. pilot realization QC；
9. DSSAT smoke；
10. final gate result；
11. unresolved risks；
12. 下一阶段建议。

所有关键结论尽量附 repo 路径、配置字段、行号、输出文件路径或 hash。

## B. PPT 阶段记录

```text
docs/yc_cli_generation_and_weather_qc.pptx
```

建议 7–10 页，至少说明：

- 为什么 003_01 被阻塞；
- WSTA 映射；
- 2004 天气复核；
- train-only `.CLI` 的来源；
- seed 复现；
- 3–5 套天气 QC；
- DSSAT smoke；
- 最终 `PASS/BLOCKED` 与下一步。

必须渲染检查 PPTX 页面，确认没有明显溢出/重叠；记录结构校验结果。

## C. 脚本

按实际需要创建，例如：

```text
scripts/verify_yc_wsta_mapping.py
scripts/audit_yc_train_weather_integrity.py
scripts/validate_yc_wgen_realizations.py
scripts/run_yc_wgen_smoke.py
```

不要为了凑文件而创建空壳脚本。

## D. 机器可读结果

至少保留：

```text
results/yc_cli_generation_and_weather_qc/wsta_mapping.json
results/yc_cli_generation_and_weather_qc/train_weather_integrity.csv
results/yc_cli_generation_and_weather_qc/weather_2004_provenance.json
results/yc_cli_generation_and_weather_qc/test_split_status.json
results/yc_cli_generation_and_weather_qc/seed_reproducibility.json
```

若 `.CLI` / pilot / smoke 成功，再增加前述相应 artifacts。

---

# Git / GitHub 要求

1. 执行前记录 `git status`、当前 branch、当前 commit。
2. 本轮只提交与 `003_02` 直接相关的文件；不要误提交已有无关修改和未追踪目录。
3. 完成后执行本地 commit，建议：

```text
chore: validate YC train-only WGEN weather pipeline
```

4. 按项目 `AGENTS.md` 执行 GitHub 备份规则。
5. 如果 `AGENTS.md` 要求用户明确确认后才能 `git push`，**不要绕过该规则**；完成本地 commit，并在报告末尾给出待用户批准的准确 push 命令。
6. 不删除此前遗留的未追踪研究/构建目录，除非能证明它们是本轮私有临时目录且删除不会影响已有结果；不确定时保留并列入 cleanup inventory。

---

# 禁止事项

1. 禁止为了完成任务而凭空创建 `.CLI` 参数。
2. 禁止使用 validation/test 信息估计天气生成器参数。
3. 禁止把旧 `CNYC.CLI` 改名后冒充 train-only `.CLI`。
4. 禁止把 217YCA deterministic scenario 当成 WGEN realization。
5. 禁止直接对四个天气变量独立加噪声后称作 WGEN。
6. 禁止选择性删除“看起来不好”的随机天气 seed。
7. 禁止启动 PPO 训练。
8. 禁止修改 LC/SY/HL/FQ。
9. 禁止覆盖旧实验结果。
10. 禁止在证据不足时把 `2000–2003` 宣称为独立 test。

---

# 最终给用户的回复格式

执行结束后，请用简洁中文逐条报告：

1. `WSTA` 是否验证，证据是什么；
2. 2004 年 `67.4 mm / 257 d` 的最终解释；
3. 2004–2013 是否全部可用于 `.CLI`；
4. `.CLI` 是否成功生成；使用什么工具/版本；只用了哪些年份；hash 是什么；
5. 是否成功生成/捕获 3–5 套新 WGEN 天气；
6. 相同 seed 是否复现，不同 seed 是否存在可测差异；
7. 天气 QC 是否通过，有无明显异常；
8. DSSAT smoke 是否通过；
9. 最终状态：`PASS_WGEN_READY` 或具体 `BLOCKED_*`；
10. 新增/修改文件；
11. Git commit；
12. GitHub push 状态；
13. 下一阶段最小工作建议。

如果最终为 `BLOCKED_*`，请明确说明**只差哪一步**，不要把整条路线描述成失败。
