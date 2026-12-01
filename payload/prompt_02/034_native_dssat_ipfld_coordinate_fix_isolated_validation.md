# 034 Native DSSAT IPFLD 坐标解析源码核对与隔离修复验证

## 0. 任务目标

本任务承接 033，对 HLA / YC 坐标传递失败进行 **native DSSAT 层的源码-二进制对应核查与隔离修复验证**。

033 已确认：

- HLA 正式 FileX 的 FIELD 坐标原本为 `-99`；
- 在隔离副本中写入真实坐标后，Gym-DSSAT / Jinja 渲染后的 FileX 能正确保留：
  - HLA longitude = `126.90000`
  - HLA latitude = `47.45000`
  - HLA elevation = `234.0`
- 但 native DSSAT 生成的 `DSSAT48.INP/INH` 仍为：
  - longitude = `-999`
  - latitude = `-99`
  - elevation = `-99`
- `WARNING.OUT` 继续报告坐标读取/传递错误；
- YC 历史运行也存在同类 native 坐标传递失败；
- 当前证据不支持修改 Python wrapper；
- 项目内已有 DSSAT 4.8.0.24 `InputModule/ipexp.for` 的 `IPFLD` 段和一个候选补丁：
  `results/yc_wgen_cli_pilot/003_06_07_02/patch/ipfld_coordinate_fix.patch`
- 033 报告指出候选源码中 `IOSTAT/ERRNUM` 条件逻辑与实际症状一致，但该补丁从未完成可验证编译，也未证明其源码与当前 Gym-DSSAT/PDI runtime 二进制完全对应。

本任务目标：

1. 确认项目中现有 `ipexp.for` / DSSAT 源码是否与当前实际运行的 PDI-enabled DSSAT 二进制版本和构建链相匹配；
2. 若能建立可信构建合同，在**项目内隔离目录**应用已有 `IPFLD` 坐标补丁；
3. 编译一个**独立、不覆盖现有 runtime** 的候选二进制；
4. 用冻结的 HLA / YC 输入做坐标门禁 A/B 验证；
5. 判断坐标 bug 是否可以被该补丁真实修复；
6. 不进入 PPO，不修改历史实验。

---

# 1. 严格安全边界

禁止：

- 覆盖当前安装的 DSSAT / Gym-DSSAT / PDI 二进制；
- 修改 `/opt/dssat_pdi/`、系统 PATH、系统级库或注册表；
- 修改正式 HLA / YC FileX；
- 修改历史 WTH；
- 修改 D222；
- 修改 029/032/033 既有结果；
- 删除旧运行证据；
- 运行正式 PPO；
- 启动大规模 seed 实验；
- 将候选补丁默认为正确修复。

只允许：

- 只读核对当前二进制、源码、构建记录；
- 在项目目录或项目允许的隔离构建目录中复制源码；
- 对隔离副本应用补丁；
- 编译独立候选二进制；
- 用固定 HLA / YC smoke 输入做小规模 A/B 测试。

若项目 `AGENTS.md` 不允许访问项目外已安装二进制，则不要越界；只使用已有项目内哈希、历史运行快照和源码记录。此时将 `runtime_binary_match_status` 保持为 `PARTIAL/UNRESOLVED`，不要猜。

---

# 2. 审计对象

## 2.1 当前 native runtime

优先核对当前实际 HLA smoke 所使用的：

- DSSAT 运行标识；
- PDI-enabled native executable；
- wrapper 指向的实际运行入口；
- 已有版本号；
- 已有 SHA-256；
- 构建元数据（如果项目内已有）。

重点复用：

- 030 工具链审计；
- 032 runtime smoke；
- 033 坐标审计；
- YC 003_06_07_01 / 003_06_07_02 历史坐标任务；
- `build_metadata.json`；
- `runtime_weather_generation_chain.md`；
- 任何 PDI-enabled DSSAT 构建说明。

输出：

`results/native_coordinate_fix_034/runtime_binary_inventory.csv`

字段至少：

- component
- path_or_record
- version
- sha256
- pdi_enabled
- evidence_type
- evidence_strength
- notes

---

## 2.2 候选源码

定位项目内保存的 DSSAT 4.8.0.24 相关源码：

重点：

- `InputModule/ipexp.for`
- `IPFLD`
- FIELD 坐标读取逻辑
- `ERRNUM` / `IOSTAT`
- 坐标有效性判断

保存：

- 源码路径；
- 版本说明；
- Git / archive来源；
- SHA-256；
- 与当前 runtime 的可比证据。

输出：

`results/native_coordinate_fix_034/source_inventory.csv`

---

# 3. 源码与二进制对应关系核查

不要仅凭 “DSSAT 4.8.0.024” 字符串相同就宣称匹配。

至少核查：

1. 版本标识是否一致；
2. PDI patch / PDI hooks 是否存在；
3. 当前 wrapper 所期待的协议是否能在源码/构建配置中找到；
4. 历史 build metadata 是否说明当前 runtime 的源码树；
5. 编译器 / makefile / build flags；
6. 依赖库；
7. 可执行文件名和启动契约；
8. 是否存在本项目实际运行过的 PDI build 产物或哈希记录。

最终给出：

`runtime_source_match_status`

仅允许：

- `MATCH_CONFIRMED`
- `MATCH_PLAUSIBLE_BUT_NOT_CONFIRMED`
- `MISMATCH`
- `UNRESOLVED`

如果不是 `MATCH_CONFIRMED`，后续即使补丁测试成功，也只能叫：

`ISOLATED_PATCH_FEASIBILITY`

不能叫“已修复当前正式 runtime”。

输出：

`results/native_coordinate_fix_034/runtime_source_match.json`

---

# 4. 复核现有 IPFLD 候选 bug

读取项目已有：

`results/yc_wgen_cli_pilot/003_06_07_02/patch/ipfld_coordinate_fix.patch`

以及对应原始 `ipexp.for`。

必须明确记录补丁前后的逻辑差异。

重点检查：

- `READ(...,IOSTAT=ERRNUM)`
- `IF(ERRNUM .EQ. 0)`
- `IF(ERRNUM .NE. 0)`
- 成功读取时是否错误将坐标设为缺失；
- 后续有效坐标判断是否与 IOSTAT 语义相反。

输出：

`docs/ipfld_bug_analysis_034.md`

要求：

- 只描述项目源码实际支持的结论；
- 不把候选解释写成已证实 runtime bug；
- 若发现已有补丁逻辑本身有问题，停止编译并记录。

---

# 5. 隔离构建前置门禁

只有满足以下条件才允许编译：

- 找到可复跑构建脚本/Makefile/CMake或明确编译命令；
- 找到 PDI 依赖；
- 不需要修改系统安装；
- 输出可以写入项目隔离目录；
- 编译不会覆盖现有二进制。

隔离目录：

`results/native_coordinate_fix_034/build_isolated/`

冻结：

- source hash；
- patch hash；
- compiler version；
- build flags；
- dependency versions；
- build command；
- timestamp。

输出：

`results/native_coordinate_fix_034/build_contract.json`

若不能满足：

- 不尝试“猜编译命令”；
- 不手工覆盖 runtime；
- `build_status = BLOCKED_BY_BUILD_CONTRACT`

然后停止。

---

# 6. 隔离补丁与编译

如果前置门禁通过：

1. 复制源码到隔离构建目录；
2. 保留 unpatched 快照；
3. 应用现有 `ipfld_coordinate_fix.patch`；
4. 保存 patch apply log；
5. 编译候选 PDI-enabled executable；
6. 记录候选二进制：
   - filename
   - size
   - SHA-256
   - version string
   - dynamic dependencies
   - build log

严禁覆盖当前 runtime。

输出：

- `build_isolated/unpatched_source_hashes.json`
- `build_isolated/patch_apply.log`
- `build_isolated/build.log`
- `build_isolated/candidate_binary_metadata.json`

---

# 7. A/B 坐标门禁验证

## 7.1 HLA

使用与 032 / 033 相同的冻结配置：

- site = HLA
- year = 2007
- treatment = 1
- scenario = `GPCC_RAW`
- weather seed = `101`
- `WTHER=W`
- `CNHL.CLI`
- FileX FIELD 测试副本：
  - XCRD = `126.90000`
  - YCRD = `47.45000`
  - ELEV = `234.0`

A 组：

- 当前/历史 native runtime（若 AGENTS 允许调用且已有入口）

B 组：

- 隔离候选二进制

比较：

- 渲染 FileX；
- `DSSAT48.INP`
- `DSSAT48.INH`
- `WARNING.OUT`
- PDI 是否握手；
- 是否完成运行；
- runtime daily weather 是否可捕获；
- weather day count；
- RAIN/SRAD/TMAX/TMIN；
- 进程峰值内存。

HLA 坐标 PASS 条件：

`DSSAT48.INP/INH` 必须与输入一致：

- longitude ≈ 126.9
- latitude ≈ 47.45
- elevation ≈ 234

并且：

- 不再出现 FIELD 坐标读取/传递警告；
- PDI runtime 仍正常；
- 作物季 smoke 完成；
- 不要求天气序列与旧 bug runtime 相同。

---

## 7.2 YC

为了确认修复不是 HLA 特例，再做一个最小 YC 坐标门禁：

使用项目内已有正确坐标副本/历史坐标：

- longitude = `116.57000`
- latitude = `36.83000`
- elevation = `22.0`

使用固定 YC smoke 配置，不做 PPO。

要求同样检查：

- native INP/INH 是否保留正确坐标；
- 坐标 warning 是否消失；
- PDI 运行是否正常。

---

# 8. 不允许使用的“假修复”

以下行为禁止作为 PASS：

- 运行后直接修改 `DSSAT48.INP/INH`；
- wrapper 在 native parse 后强行注入坐标；
- 只看 CLI/WTH 头部坐标；
- 只看 FileX 渲染文本；
- 忽略 WARNING.OUT；
- 只因为模型能跑就宣称坐标成功；
- 修改系统正式二进制后再测试。

必须证明：

`有效 FileX → native parser → INP/INH`

坐标真实通过。

---

# 9. 天气结果解释边界

如果补丁后天气序列与旧 runtime 不同：

这不是自动失败。

因为修复坐标可能合理改变：

- WGEN运行条件；
- 气候空间参数；
- downstream weather state。

必须记录差异，但不能要求与旧错误坐标序列相同。

本任务只判断：

- 坐标传递是否修复；
- PDI/runtime 是否仍可运行。

不做气候 QA，不放行 PPO。

---

# 10. 输出

总目录：

`results/native_coordinate_fix_034/`

至少生成：

- `runtime_binary_inventory.csv`
- `source_inventory.csv`
- `runtime_source_match.json`
- `build_contract.json`
- `candidate_binary_metadata.json`（若编译）
- `hla_ab_coordinate_gate.csv`
- `yc_ab_coordinate_gate.csv`
- `warning_comparison.csv`
- `runtime_compatibility.json`
- `final_gate.json`

报告：

`docs/native_dssat_ipfld_coordinate_fix_034.md`

以及：

`docs/ipfld_bug_analysis_034.md`

---

# 11. final_gate.json

至少：

```json
{
  "task": "034",
  "purpose": "NATIVE_IPFLD_COORDINATE_FIX_ISOLATED_VALIDATION",
  "existing_runtime_modified": false,
  "historical_results_modified": false,
  "ppo_executed": false,
  "runtime_source_match_status": "",
  "build_status": "",
  "hla_coordinate_gate": "",
  "yc_coordinate_gate": "",
  "pdi_runtime_compatibility": "",
  "candidate_patch_status": "",
  "formal_runtime_replacement_authorized": false,
  "recommended_next_step": ""
}
```

状态建议：

`candidate_patch_status`：

- `VALIDATED_IN_ISOLATION`
- `FAILED`
- `BLOCKED`
- `INCONCLUSIVE`

---

# 12. 中文报告必须回答

1. 当前实际 runtime 与项目保存源码是否能够确认对应？
2. `IPFLD` 中的 ERRNUM/IOSTAT 逻辑是否确实可疑？
3. 现有 patch 是否能成功应用和编译？
4. HLA 修复后 INP/INH 是否保留 126.9 / 47.45 / 234？
5. YC 修复后是否也能保留 116.57 / 36.83 / 22？
6. 坐标 warning 是否消失？
7. PDI 协议和 runtime weather capture 是否仍正常？
8. 是否有证据允许未来建立一个新的“修复版 runtime”实验分支？
9. 是否需要重跑旧 YC 结果？
   - 本任务只能提出影响评估建议；
   - 不得自动宣布旧结果失效；
   - 不得自动重跑。

---

# 13. Git 与版本管理

不要提交：

- 大型编译中间文件；
- 当前正式 runtime 副本；
- 系统安装文件。

可提交：

- 034 prompt；
- patch；
- 小型源码 diff；
- build metadata；
- QA CSV/JSON；
- 中文报告。

未经用户明确确认不得 push。

---

# 14. 停止条件

本任务完成以下任一情况后停止：

## PASS 路线

- runtime/source 对应关系足够可信；
- 隔离补丁成功编译；
- HLA 坐标门禁 PASS；
- YC 坐标门禁 PASS；
- PDI runtime 兼容性 PASS。

然后：

`recommended_next_step = DESIGN_NEW_FIXED_RUNTIME_BRANCH_BEFORE_HLA_SEED_PILOT`

不要直接进入 035。

## BLOCKED 路线

若：

- 源码与 runtime 无法对应；
- 无法隔离编译；
- PDI 构建合同缺失；

则：

记录 blocker 后停止。

禁止：

- 替换正式 runtime；
- 修改历史结果；
- 启动 PPO；
- 启动大规模天气实验。
