# 003_06_07：修复 YC FileX 坐标到 DSSAT Runtime 的传递并重跑 Crop Smoke

## 一、任务定位

当前 YC 随机天气增强主线状态：

```text
WGEN / CLI pipeline ✅
weather_seed reproducibility/diversity ✅
weather QC ✅ PASS_WITH_NOTES
DSSAT crop smoke ✅ PASS
runtime coordinate propagation ❌ BLOCKER
PPO ❌ NOT ALLOWED YET
```

上一轮已经确认：

```text
YC station metadata:
LAT  = 36.830
LONG = 116.570
ELEV = 22 m
```

但在 historical control、seed 101、seed 104 的 DSSAT runtime 中：

```text
CYCRDin
CXCRDin
CELEVin
```

没有成功接收 FileX 坐标，最终 runtime 坐标被置零；`Summary.OUT` 坐标为空。

这个问题：

- 在 historical-weather control 中也存在；
- 不是 WGEN 引入；
- 不是 `CNYC.CLI` 引入；
- 不是 random_weather=True 独有；
- 已被上一轮归类为 PPO blocker。

本任务只解决坐标传递。

---

# 二、本任务唯一目标

追踪并修复：

```text
YC FileX / template
    ↓
Gym-DSSAT / PDI rendering
    ↓
DSSAT48.INP
    ↓
DSSAT runtime
```

中：

```text
LAT = 36.830
LONG = 116.570
ELEV = 22
```

到底在哪一步丢失。

成功标准：

```text
runtime actually receives:
LAT 36.830
LONG 116.570
ELEV 22
```

而不是仅仅：

```text
template contains coordinates
```

或：

```text
FileX visually looks correct
```

---

# 三、不要再重复做的事情

本轮禁止重新：

```text
诊断 WGEN
修改 CNYC.CLI
重新拟合天气
修改 wet-day threshold
做 weather QC
修改 PPO
修改 reward
修改 action/observation space
修改其他站点
```

正式 corrected CLI 保持：

```text
results/yc_wgen_cli_pilot/003_06_05_02/final/CNYC.CLI
SHA256:
65CF134600A5881706A5D435E1A09B276ED92A21FA5ABE2E18AAF63AF1E3A929
```

冻结天气保持：

```text
results/yc_weather_gapfill_finalize/yc_wgen_fitting_weather_2004_2013.csv
SHA256:
4B8FFE9E881D0A0743921B78B9C0E0EBFB1D2D645C5AA9737948B2B088ED7B34
```

---

# 四、已有证据

上一轮已经做过多次 isolated FileX 格式尝试。

已知：

1. FileX 隔离副本中可以写入坐标；
2. 模板层固定宽度检查可以通过；
3. 但 DSSAT 运行时：
   - `DSSAT48.INP` 仍保留坐标 placeholder；
   - `Summary.OUT` 坐标为空；
   - `WARNING.OUT` 显示 `CYCRDin/CXCRDin/CELEVin` 最终置零。

因此：

> 本任务不要继续停留在“FileX 看起来排版正确”的层面。

必须继续追踪：

```text
谁读取 FileX
谁生成 DSSAT48.INP
坐标变量在哪个函数被解析
变量名如何映射
为什么 placeholder 没被替换
```

---

# 五、第一步：建立坐标数据流追踪表

创建：

```text
results/yc_wgen_cli_pilot/003_06_07/coordinate_trace.csv
```

至少包含：

```text
stage
file_or_function
variable_name
expected_value
observed_value
status
evidence
```

必须追踪以下节点：

```text
1. source FileX / source template
2. rendered isolated FileX
3. Gym-DSSAT/PDI parsed variables
4. generated DSSAT48.INP
5. runtime INFO/WARNING
6. Summary.OUT or equivalent runtime output
```

对：

```text
LAT
LONG
ELEV
```

分别追踪。

---

# 六、第二步：代码级追踪变量来源

搜索项目与已安装 Gym-DSSAT/PDI 代码中与以下关键词有关的逻辑：

```text
LAT
LONG
ELEV
XCRD
YCRD
ELEV
CXCRDin
CYCRDin
CELEVin
DSSAT48.INP
FileX
MAKEFW
```

目标是明确：

```text
FileX coordinate field
→ Python/PDI variable
→ rendered DSSAT input variable
```

的具体代码路径。

输出：

```text
results/yc_wgen_cli_pilot/003_06_07/coordinate_code_path.md
```

要求具体到：

```text
file
function/class
line/logic
input variable
output variable
```

不要只写概念描述。

---

# 七、第三步：检查变量映射是否错误

重点检查以下可能性：

```text
1. LAT/LONG/ELEV 根本没有被 parser 读取
2. X/Y 坐标方向映射反了
3. expected field names 与 template field names 不一致
4. variable exists but not passed into DSSAT48.INP renderer
5. renderer key name mismatch
6. default zero overwrites parsed values
7. placeholder substitution never triggered
8. FileX section/line parsing范围错误
9. fixed-width parser index off-by-one
10. runtime wrapper deliberately ignores coordinates
```

每一项都必须基于代码或运行证据判断：

```text
SUPPORTED
REJECTED
NOT_APPLICABLE
```

---

# 八、第四步：建立最小 reproducible probe

不要直接重跑完整 crop smoke。

先做一个最小 probe，只验证：

```text
input coordinates
→ DSSAT48.INP coordinates
```

例如新增：

```text
scripts/debug_yc_coordinate_propagation.py
```

或使用项目已有 debug 方式。

probe 必须输出：

```text
expected_lat
expected_long
expected_elev

rendered_filex_values
parsed_internal_values
dssat48_inp_values
```

成功前不进入 DSSAT crop simulation。

---

# 九、第五步：最小修复

如果定位到 bug：

只修：

```text
coordinate parsing
coordinate mapping
coordinate propagation
coordinate template substitution
```

中的必要部分。

禁止：

```text
硬编码 YC 坐标到 DSSAT executable
全局覆盖所有站点坐标
修改 DSSAT 数值模型
```

允许：

> 在通用代码中修复正确的字段映射，并通过显式输入把 YC 坐标传下去。

如果只能先对 YC isolated runner 做修复：

必须清楚标记：

```text
YC-specific temporary fix
```

并说明未来扩展五站点前需要如何泛化。

---

# 十、修复后必须验证 `DSSAT48.INP`

修复后先检查：

```text
DSSAT48.INP
```

必须真实出现：

```text
36.830
116.570
22
```

或 DSSAT 对应合法格式中的等价值。

不得只检查源 FileX。

生成：

```text
results/yc_wgen_cli_pilot/003_06_07/dssat48_coordinate_check.json
```

至少包含：

```text
lat_expected
lat_actual
long_expected
long_actual
elev_expected
elev_actual
pass
```

---

# 十一、修复后重跑三组 smoke

只有 `DSSAT48.INP` 坐标检查通过后，才串行运行：

```text
1. historical-weather control
2. weather_seed=101
3. weather_seed=104
```

保持与上一轮完全相同：

```text
same YC treatment
same cultivar
same soil
same management
same corrected CNYC.CLI
same DSSAT 4.8.0.024 runtime
```

唯一变化：

```text
coordinate propagation fix
```

---

# 十二、必须比较修复前后 crop output

比较：

```text
before coordinate fix
vs
after coordinate fix
```

对三组分别报告：

```text
anthesis
maturity
season length
yield
biomass
irrigation
fertilizer
N uptake
water stress summary
N stress summary
```

目标不是要求结果“不变”。

目标是：

> 明确坐标修复是否实际改变作物输出，以及改变多少。

生成：

```text
coordinate_fix_crop_output_comparison.csv
```

---

# 十三、Warning 验证

修复后重点检查：

```text
CYCRDin
CXCRDin
CELEVin
```

相关 warning 是否消失。

同时保留：

```text
PHOTO L -> C
STONES default
ADCOEF default
```

如果它们仍是 historical baseline existing warnings：

继续标记为 baseline limitation，不在本轮修。

---

# 十四、PPO 准入判据

只有以下全部满足，才允许：

```text
PPO_COORDINATE_GATE_PASS
```

要求：

```text
1. FileX/rendered input 中坐标正确
2. DSSAT48.INP 中坐标正确
3. runtime 不再将坐标置零
4. Summary.OUT 或可验证 runtime 输出显示坐标已接收
5. historical control 正常结束
6. seed 101 正常结束
7. seed 104 正常结束
8. crop outputs 有限且物候顺序合理
9. 没有新的 fatal error
```

如果仍失败：

状态：

```text
BLOCKED_BEFORE_PPO
```

并明确具体丢失点。

---

# 十五、测试要求

新增 regression tests，至少覆盖：

```text
coordinate parse
coordinate mapping
coordinate rendering
DSSAT48.INP substitution
LAT/LONG/ELEV preservation
```

如果修改公共 wrapper：

还要测试：

```text
默认 historical behavior 不被破坏
其他站点配置接口不被硬编码
```

必须运行相关 pytest。

报告：

```text
tests_run
tests_passed
tests_failed
```

---

# 十六、结果目录

全部结果保存：

```text
results/yc_wgen_cli_pilot/003_06_07/
```

建议：

```text
coordinate_trace.csv
coordinate_code_path.md
dssat48_coordinate_check.json
runtime/
├── historical_control/
├── seed_101/
└── seed_104/
coordinate_fix_crop_output_comparison.csv
warning_comparison.csv
experiment_log.md
```

---

# 十七、实验报告

只生成中文 Markdown 实验报告：

```text
docs/yc_dssat_coordinate_propagation_fix.md
```

不制作 PPT/PPTX。

报告至少包括：

```text
1. task scope
2. previous blocker
3. coordinate data-flow trace
4. code-level root cause
5. minimal fix
6. DSSAT48.INP verification
7. runtime verification
8. warning comparison
9. crop output before/after comparison
10. regression tests
11. PPO readiness decision
12. remaining issues
13. files changed
14. git status
```

同时保留必要 CSV/JSON/TXT 机器记录。

---

# 十八、禁止事项

禁止：

```text
PPO training
PPO hyperparameter tuning
reward changes
action/observation changes
WGEN refit
wet-day threshold changes
validation weather fitting
other-site model changes
fabricating missing soil data
removing warnings without evidence
PPT/PPTX creation
```

---

# 十九、Git 与 GitHub

完成后：

1. `git diff`
2. 只 stage 本任务文件
3. local commit
4. commit message：

```text
fix: propagate YC coordinates into DSSAT runtime
```

5. 不清理无关工作区改动
6. 未经用户明确批准：

```text
git push = NO
```

记录：

```text
GitHub backup pending explicit user approval
```

---

# 二十、最终终端摘要

必须返回：

```text
=== YC DSSAT COORDINATE PROPAGATION FIX SUMMARY ===

expected_lat:
expected_long:
expected_elev:

root_cause:
root_cause_status:

source_filex_coordinates:
rendered_filex_coordinates:
parsed_internal_coordinates:
dssat48_inp_coordinates:
runtime_coordinates:

coordinate_warning_resolved:

historical_control_status:
seed_101_status:
seed_104_status:

crop_output_changed_after_fix:
crop_output_comparison_path:

remaining_baseline_warnings:

tests_status:

ppo_coordinate_gate:
yc_random_weather_ppo_ready:

wgen_modified: NO
cli_modified: NO
weather_fitting_modified: NO
ppo_training_run: NO
other_sites_modified: NO
ppt_created: NO

recommended_next_step:

report_md:
results_directory:

git_commit:
git_push: NO
github_backup_status:
```

成功时：

```text
ppo_coordinate_gate: PPO_COORDINATE_GATE_PASS
yc_random_weather_ppo_ready: YES
recommended_next_step: design YC random-weather PPO pilot
```

失败时：

```text
ppo_coordinate_gate: BLOCKED_BEFORE_PPO
yc_random_weather_ppo_ready: NO
```

并写明坐标具体在哪一步仍然丢失。
