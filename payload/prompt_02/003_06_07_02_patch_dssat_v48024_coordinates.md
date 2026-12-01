# 003_06_07_02：基于 DSSAT v4.8.0.24 精确修复 IPFLD 坐标读取 Bug 并验证 PPO 坐标门禁

## 一、任务背景

前序任务已经确认：

```text
Gym-DSSAT Python distribution: gym-dssat-pdi 0.0.5
DSSAT runtime: 4.8.0.024
rendered YC FileX coordinates:
  XCRD/LONG = 116.570
  YCRD/LAT  = 36.830
  ELEV      = 22

but runtime:
  DSSAT48.INP/INH = sentinel coordinates
  Summary.OUT coordinates blank
  CYCRDin/CXCRDin/CELEVin transfer warnings
```

上一轮将失效边界定位到 native DSSAT `IPFLD`。

现在已经进一步确认：

> DSSAT 官方 GitHub 仓库存在与 runtime 对应的 tag `v4.8.0.24`，其 `InputModule/ipexp.for::IPFLD` 中存在明确的 `IOSTAT` 条件反写 Bug。

官方 `v4.8.0.24` 代码：

```fortran
READ(CXCRD,'(F15.0)', IOSTAT=ERRNUM) XCRD
IF(ERRNUM .EQ. 0) THEN
   XCRD = -999.0
   ...
ENDIF

READ(CYCRD,'(F15.0)', IOSTAT=ERRNUM) YCRD
IF(ERRNUM .EQ. 0) THEN
   YCRD = -99.0
   ...
ENDIF

READ(CELEV,'(F9.0)', IOSTAT=ERRNUM) ELEV
IF(ERRNUM .EQ. 0) THEN
   ELEV = -99.0
   ...
ENDIF
```

而 Fortran `IOSTAT=0` 表示读取成功。

同一版本随后还以：

```fortran
... .AND. ERRNUM .NE. 0
```

作为坐标传递条件之一，因此成功读取时反而会进入默认坐标分支。

官方 `v4.8.5.0` 已将这些判断修正为：

```fortran
IF(ERRNUM .NE. 0) THEN
```

并移除坐标有效性条件中的错误 `ERRNUM .NE. 0` 限制。

因此本轮不再继续泛化寻找 root cause，而是：

> 在**隔离的 DSSAT v4.8.0.24 源码构建**中，仅回移这一个坐标读取修复，生成独立 patched binary，验证 runtime 坐标与作物输出。

---

# 二、任务原则

## 2.1 不升级整个 DSSAT

本任务禁止直接把生产 runtime 从：

```text
DSSAT 4.8.0.024
```

整体替换成：

```text
DSSAT 4.8.5
```

原因：

- 当前 YC 校准与既有 baseline 建立在 4.8.0.024 上；
- 本轮只解决已明确定位的坐标 parser bug；
- 应最小化模型版本变化与额外行为变化。

目标是：

```text
DSSAT v4.8.0.24 source
+
minimal IPFLD coordinate bug patch
=
isolated patched 4.8.0.24 binary
```

---

## 2.2 不覆盖当前 runtime

禁止覆盖：

```text
/opt/dssat_pdi/dscsm048
```

禁止修改已安装：

```text
/opt/gym_dssat_pdi/
```

必须生成独立 binary，例如：

```text
results/yc_wgen_cli_pilot/003_06_07_02/build/dscsm048_coordfix
```

或项目允许的隔离 build 路径。

---

## 2.3 不改变 WGEN / CLI / 天气 / PPO

保持：

```text
CNYC.CLI unchanged
frozen weather unchanged
wet-day definition unchanged
WGEN formulas unchanged
PPO not run
other sites untouched
```

---

# 三、第一步：取得精确官方源代码

使用官方仓库：

```text
https://github.com/DSSAT/dssat-csm-os
```

精确 checkout：

```text
tag = v4.8.0.24
```

必须验证：

```text
git tag / commit identity
InputModule/ipexp.for
version markers
```

不得使用：

```text
develop
master/main
v4.8.5 source as build base
```

v4.8.5 只能用于对照修复。

源码可以放在：

```text
results/yc_wgen_cli_pilot/003_06_07_02/upstream_source/
```

或其他隔离目录。

### Git 要求

完整上游 DSSAT 源码：

```text
不要 stage
不要 commit
```

只提交：

```text
patch/diff
build metadata
tests
experiment report
machine-readable results
```

---

# 四、第二步：生成最小补丁

对比：

```text
v4.8.0.24 InputModule/ipexp.for::IPFLD
vs
v4.8.5.0 corresponding coordinate block
```

只提取与：

```text
CXCRD
CYCRD
CELEV
XCRD
YCRD
ELEV
ERRNUM
```

直接有关的必要修复。

预期至少包括：

```diff
- IF(ERRNUM .EQ. 0) THEN
+ IF(ERRNUM .NE. 0) THEN
```

对：

```text
XCRD
YCRD
ELEV
```

三处分别修正。

并检查 v4.8.5 对坐标有效性判断：

```fortran
IF(YCRD ... XCRD ... ) THEN
```

是否删除了：

```fortran
.AND. ERRNUM .NE. 0
```

如果是：

在 v4.8.0.24 patch 中同步移除该错误限制。

---

# 五、不要盲目复制 v4.8.5 其他改动

必须生成：

```text
results/yc_wgen_cli_pilot/003_06_07_02/patch/ipfld_coordinate_fix.patch
```

并明确：

```text
changed source file count
changed source lines
semantic changes
```

目标：

```text
only coordinate IOSTAT / transfer-gate bug
```

禁止将：

```text
PMWD
PMALB
new variables
unrelated 4.8.5 changes
```

带入 4.8.0.24。

---

# 六、第三步：静态验证 patch

必须验证 patched source：

```text
READ success -> retain coordinate
READ failure -> sentinel + warning
valid coordinates -> PUT FIELD values
invalid/missing coordinates -> sentinel
```

增加至少一个独立逻辑测试/fixture，覆盖：

### valid YC

```text
XCRD = 116.570
YCRD = 36.830
ELEV = 22
```

### valid non-YC

例如：

```text
XCRD = -93.65
YCRD = 42.03
ELEV = 310
```

### invalid/missing

```text
blank / malformed
```

确保无 YC 硬编码。

---

# 七、第四步：构建 isolated patched binary

先检查当前容器/环境是否具备 DSSAT v4.8.0.24 官方构建所需：

```text
compiler
cmake/make or official build system
dependencies
```

优先按 v4.8.0.24 repository 自带 build instructions 构建。

输出：

```text
build/dscsm048_coordfix
```

记录：

```text
compiler version
build command
source tag
source commit
patch SHA256
binary SHA256
```

保存：

```text
build_metadata.json
```

---

# 八、构建失败时的边界

如果无法编译：

不得修改原 binary。

必须具体报告：

```text
missing compiler/dependency
exact build command
exact error
smallest required environment fix
```

状态：

```text
BLOCKED_AT_ISOLATED_BUILD
```

不要回退成“源码未知”。

---

# 九、第五步：patched binary 身份检查

必须确认 patched binary：

```text
基于 v4.8.0.24
```

而不是意外链接/调用其他 DSSAT binary。

记录：

```text
binary path
SHA256
runtime version output / Summary marker
```

如果 version string 仍显示：

```text
4.8.0.024
```

记录：

```text
base_runtime_version_preserved = YES
```

同时明确：

```text
local patch = IPFLD coordinate fix
```

---

# 十、第六步：先做坐标门禁，不跑完整实验

使用：

```text
historical control
```

和 patched binary。

检查：

```text
rendered FileX
DSSAT48.INP
DSSAT48.INH
WARNING.OUT
Summary.OUT
```

要求：

```text
X/LONG = 116.570
Y/LAT  = 36.830
ELEV   = 22
```

并确认：

```text
coordinate read warnings disappear
coordinate transfer warnings disappear
Summary.OUT coordinates present
```

成功：

```text
PATCHED_COORDINATE_GATE_PASS
```

失败：

立即停止，不跑 seeds。

---

# 十一、第七步：历史 control before/after 比较

如果坐标门禁 PASS：

运行 patched：

```text
historical-weather control
```

与既有 unpatched historical control 对比：

```text
anthesis
maturity
season length
yield
biomass
irrigation
fertilizer
N uptake
water stress
N stress
```

输出：

```text
historical_control_before_after.csv
```

不要求输出必须相同。

目标：

> 实际量化这个官方 bug 修复对 YC crop simulation 是否有影响。

---

# 十二、第八步：seed 101 与 seed 104

historical control PASS 后，继续运行：

```text
weather_seed = 101
weather_seed = 104
```

保持：

```text
same corrected CNYC.CLI
same FileX
same soil
same cultivar
same management
same weather seeds
same Gym-DSSAT interface
```

唯一模型变化：

```text
unpatched 4.8.0.024
→ patched 4.8.0.024 coordinate fix
```

---

# 十三、三组 before/after 比较

生成：

```text
coordinate_patch_crop_output_comparison.csv
```

行：

```text
historical_control
seed_101
seed_104
```

列至少：

```text
before_anthesis
after_anthesis
before_maturity
after_maturity

before_yield
after_yield
yield_delta
yield_relative_delta_pct

before_biomass
after_biomass
biomass_delta

before_N_uptake
after_N_uptake
N_uptake_delta

water_stress_before/after
N_stress_before/after
```

不要因为变化为 0 就认为测试没意义。

---

# 十四、Warning 审计

修复后确认原：

```text
36 coordinate class-C events
```

是否消失。

单独报告剩余：

```text
PHOTO L -> C
STONES default
ADCOEF default
```

如果它们仍与 historical baseline 一致：

保持：

```text
BASELINE_EXISTING_WARNING
```

本轮不修。

---

# 十五、是否需要以后使用 patched binary

必须给出工程判断：

如果：

```text
坐标 bug confirmed
patched binary gate PASS
```

则后续 YC random-weather PPO 不应继续使用已知存在坐标 bug 的原始 binary。

建议将 patched binary 作为：

```text
controlled project runtime artifact
```

并记录：

```text
base = DSSAT v4.8.0.24
patch = IPFLD coordinate IOSTAT fix backported from later upstream behavior
```

不要称其为官方原版 4.8.0.024。

建议命名：

```text
DSSAT 4.8.0.024 + project coordinate patch
```

---

# 十六、PPO 最终准入门禁

只有全部满足：

```text
1. exact v4.8.0.24 source used
2. patch limited to confirmed coordinate bug
3. isolated build successful
4. DSSAT48.INP/INH coordinates correct
5. Summary.OUT coordinates correct
6. coordinate warnings resolved
7. historical control ends normally
8. seed 101 ends normally
9. seed 104 ends normally
10. crop output comparison complete
11. no new fatal issue
```

才输出：

```text
PPO_COORDINATE_GATE_PASS
YC_RANDOM_WEATHER_PPO_READY = YES
```

---

# 十七、文档与结果

只生成中文 Markdown：

```text
docs/yc_dssat_v48024_coordinate_patch_validation.md
```

不生成 PPT/PPTX。

结果目录：

```text
results/yc_wgen_cli_pilot/003_06_07_02/
```

建议：

```text
patch/
  ipfld_coordinate_fix.patch

build/
  build_metadata.json
  dscsm048_coordfix   # binary may be gitignored if large

validation/
  source_diff_audit.json
  coordinate_gate.json
  warning_comparison.csv

runtime/
  historical_control/
  seed_101/
  seed_104/

historical_control_before_after.csv
coordinate_patch_crop_output_comparison.csv
experiment_log.md
```

---

# 十八、Git

完整 DSSAT upstream source 不提交。

patched binary 是否提交：

```text
按项目仓库大小与既有规则决定
```

若不提交 binary：

必须提交：

```text
exact source tag
source commit
patch
build instructions
binary SHA256
```

本地 commit message：

```text
fix: validate DSSAT v4.8.0.24 coordinate patch
```

未经用户明确批准：

```text
git push = NO
```

---

# 十九、最终摘要

必须返回：

```text
=== DSSAT V4.8.0.24 COORDINATE PATCH VALIDATION SUMMARY ===

upstream_repo:
upstream_tag:
upstream_commit:

confirmed_source_bug:
bug_lines:
later_upstream_fix_reference:

patch_path:
patch_scope:
unrelated_source_changes: NO

build_status:
compiler:
patched_binary:
patched_binary_sha256:
base_runtime_version_preserved:

coordinate_gate:
filex_coordinates:
dssat48_inp_coordinates:
dssat48_inh_coordinates:
summary_coordinates:
coordinate_warnings_resolved:

historical_control_status:
seed_101_status:
seed_104_status:

crop_output_comparison_path:
material_output_change_detected:

remaining_baseline_warnings:

ppo_coordinate_gate:
yc_random_weather_ppo_ready:

original_binary_modified: NO
installed_package_modified: NO
wgen_modified: NO
cli_modified: NO
weather_fitting_modified: NO
ppo_training_run: NO
ppt_created: NO

recommended_next_step:

report_md:
results_directory:

tests_status:
git_commit:
git_push: NO
github_backup_status:
```

成功时：

```text
confirmed_source_bug: YES
coordinate_gate: PASS
ppo_coordinate_gate: PPO_COORDINATE_GATE_PASS
yc_random_weather_ppo_ready: YES
recommended_next_step: close 003 series and start 004 YC random-weather PPO experiment
```
