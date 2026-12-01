# 004_01：YC WGEN 参数方法审计与完整随机年份生成/质量验证

## 一、任务定位

003 系列已经完成了 YC 随机天气基础设施验证：

```text
2004–2013 frozen observed weather ✅
build_dssat_cli.py ✅
CNYC.CLI ✅
DSSAT WGEN ✅
weather_seed reproducibility ✅
weather_seed diversity ✅
basic weather QC ✅
```

现在进入 004 系列。

本轮 **不训练 PPO**。

本任务只回答两个科学问题：

```text
Q1. 我们拟合 WGEN 参数的方法是否正确？
Q2. 用这套参数生成的完整随机年份，是否具有合理的禹城气候统计特征？
```

只有这两个问题都通过，下一步才进入：

```text
004_02 = YC random-weather PPO training experiment
```

---

# 二、本轮总体结构

本任务分为两个 Gate：

## Gate A：WGEN 参数方法审计

逐参数核对：

```text
DSSAT/WGEN 定义
→ 官方文档/源码
→ 我们的计算公式
→ build_dssat_cli.py 实现
→ CNYC.CLI 输出
```

## Gate B：完整随机年份 ensemble 生成与气候质量验证

目标：

```text
生成至少 100 个完整 synthetic years
→ 与 2004–2013 fitting period 比较
→ 与 2014–2023 independent observed period 比较
→ 判断 synthetic climate 是否合理
```

---

# 三、冻结输入

正式拟合期数据：

```text
results/yc_weather_gapfill_finalize/yc_wgen_fitting_weather_2004_2013.csv
```

SHA256：

```text
4B8FFE9E881D0A0743921B78B9C0E0EBFB1D2D645C5AA9737948B2B088ED7B34
```

时间：

```text
2004-01-01 ~ 2013-12-31
3653 days
```

核心变量：

```text
RAIN
SRAD
TMAX
TMIN
```

正式 CLI：

```text
results/yc_wgen_cli_pilot/003_06_05_02/final/CNYC.CLI
```

SHA256：

```text
65CF134600A5881706A5D435E1A09B276ED92A21FA5ABE2E18AAF63AF1E3A929
```

独立验证期：

```text
2014–2023 observed YC weather
```

### 重要

2014–2023：

```text
不得用于：
WGEN fitting
参数重估
bias correction
threshold tuning
synthetic weather rejection/re-generation
```

只能用于：

```text
independent validation
```

---

# 四、参考方法与核心文献

本任务方法核对应优先参考：

1. Richardson, C. W. (1981).  
   *Stochastic simulation of daily precipitation, temperature, and solar radiation*.  
   Water Resources Research, 17(1), 182–190.  
   DOI: 10.1029/WR017i001p00182

2. Richardson, C. W., & Wright, D. A. (1984).  
   *WGEN: A model for generating daily weather variables*.  
   USDA Agricultural Research Service, ARS-8.

3. Soltani, A., Latifi, N., & Nasiri, M. (2000).  
   *Evaluation of WGEN for generating long term weather data for crop simulations*.  
   Agricultural and Forest Meteorology, 102(1), 1–12.  
   DOI: 10.1016/S0168-1923(00)00100-3

4. Soltani, A., & Hoogenboom, G. (2007).  
   *Assessing crop management options with crop simulation models based on generated weather data*.  
   Field Crops Research, 103(3), 198–207.  
   DOI: 10.1016/j.fcr.2007.06.003

5. DSSAT Weather Module / WeatherMan / WGEN documentation and source.

6. Wang, Z., Xiao, S., Wang, J., Parab, A., & Patel, S. (2025).  
   *Reinforcement Learning-Based Agricultural Fertilization and Irrigation Considering N₂O Emissions and Uncertain Climate Variability*.  
   AgriEngineering, 7(8), 252.  
   DOI: 10.3390/agriengineering7080252

---

# 五、Gate A：逐参数审计 build_dssat_cli.py

审计：

```text
scripts/build_dssat_cli.py
```

必须逐个核对当前 CLI 中 14 个 WGEN 参数：

```text
SDMN
SDSD
SWMN
SWSD

XDMN
XDSD
XWMN
XWSD

NAMN
NASD

ALPHA
RTOT
PDW
RNUM
```

---

# 六、每个参数都必须建立完整证据链

生成：

```text
results/yc_wgen_cli_pilot/004_01/parameter_audit/wgen_parameter_audit.csv
```

字段至少：

```text
parameter
plain_language_meaning
DSSAT_definition
reference_source
reference_formula_or_logic
wet_or_dry_condition
monthly_or_other_scope
our_formula_or_logic
our_code_location
matches_reference
difference_if_any
impact
status
```

状态：

```text
PASS
PASS_WITH_NOTE
FAIL
```

---

# 七、必须特别核对的参数逻辑

## 7.1 Wet-day definition

当前 fitting 使用：

```text
RAIN > 0.0 mm
```

必须确认：

```text
为什么采用该定义
DSSAT 实际 fitting code 是否如此
文档是否存在 0.01 inch / 0.254 mm 描述
两者差异如何解释
```

本轮：

```text
不改变 wet-day threshold
```

只做方法审计和记录。

---

## 7.2 PDW

必须明确：

```text
PDW = P(wet today | dry previous day)
```

核对：

```text
transition counting
month assignment
cross-month transition
cross-year transition
initial previous-state treatment
```

---

## 7.3 RNUM

必须明确：

```text
monthly mean number of wet days
```

并核对 DSSAT 如何由：

```text
RNUM
PDW
days_in_month
```

推导其他降雨发生概率。

---

## 7.4 RTOT

必须明确：

```text
mean monthly precipitation total
```

核对：

```text
annual aggregation first?
monthly total per year?
then average across years?
```

---

## 7.5 ALPHA

必须核对：

```text
Gamma shape parameter
```

包括：

```text
fitting formula
Greenwood–Durand approximation if applicable
low-sample behavior
alpha >= 1 treatment / 0.998 handling
```

不能只确认代码“能运行”。

---

## 7.6 SRAD / TMAX dry-wet parameters

分别核对：

```text
SDMN / SDSD
SWMN / SWSD

XDMN / XDSD
XWMN / XWSD
```

确认：

```text
dry/wet classification
mean definition
sample SD vs population SD
monthly grouping
missing-value handling
```

---

## 7.7 TMIN

核对：

```text
NAMN / NASD
```

确认 DSSAT/WGEN 是否：

```text
pooled wet+dry
```

以及我们的实现是否一致。

---

# 八、参数审计的独立重算

不要只看原代码。

新增一个：

```text
independent audit implementation
```

独立重算：

```text
12 months × 14 parameters = 168 parameter-month values
```

然后与：

```text
build_dssat_cli.py output
```

逐值比较。

保存：

```text
parameter_independent_crosscheck.csv
```

要求：

```text
168/168 explainable
```

允许因：

```text
output rounding
F5.0 serialization
```

产生格式差异，但未序列化的原始数值必须一致。

---

# 九、Gate A 判定

只有：

```text
parameter_method_status = PASS
```

或：

```text
PASS_WITH_DOCUMENTED_NOTE
```

才进入完整 synthetic-year 生成。

若任何关键参数定义与 DSSAT/WGEN 不一致：

```text
STOP
```

不要继续大规模生成天气。

---

# 十、Gate B：生成“完整随机年份”，而不是 crop-season fragment

前序 101–105 只捕获了：

```text
116–120 day crop-season weather
```

不能用于：

```text
annual rainfall validation
```

本轮必须生成真正的：

```text
January 1 → December 31
```

完整 synthetic years。

---

# 十一、完整年份生成路径审计

先确认当前 DSSAT/WGEN 如何最安全地生成完整 365/366 天 sequence。

优先顺序：

```text
1. DSSAT/WGEN official full-year weather-generation path
2. existing WeatherMan/WGEN utility if available
3. minimal isolated DSSAT weather-generation run
```

### 禁止

```text
通过作物成熟日期截断的 Gym episode
```

冒充完整年份。

### 禁止

```text
自己重新实现 WGEN 随机生成器
```

本轮随机天气本体必须仍由：

```text
DSSAT WGEN
```

生成。

---

# 十二、生成 ensemble

目标：

```text
N = 100 complete synthetic years
```

weather_seed 建议：

```text
1001–1100
```

或其他连续、可记录的 100 个 seed。

每个 synthetic year 保存：

```text
DATE
DOY
RAIN
SRAD
TMAX
TMIN
weather_seed
```

目录：

```text
results/yc_wgen_cli_pilot/004_01/synthetic_years/
```

每个 seed 独立文件。

---

# 十三、完整年份基础门禁

每个 synthetic year 必须：

```text
365 or 366 daily rows
continuous dates
no duplicates
no NaN/Inf

RAIN >= 0
SRAD >= 0
TMAX >= TMIN
```

同 seed reproducibility：

随机抽至少：

```text
5 seeds
```

重复生成，要求逐日完全一致。

different-seed diversity：

```text
100 seeds should not collapse to identical sequences
```

---

# 十四、历史参考数据结构

建立三个 dataset：

```text
A. fitting observed:
2004–2013

B. independent observed:
2014–2023

C. synthetic:
100 complete years
```

保持统计口径完全一致。

---

# 十五、降雨是首要质量指标

本研究首先必须证明：

> synthetic normal years 的降雨量符合 YC 已有历史气象记录的合理范围。

必须计算每年：

```text
annual_rainfall
annual_wet_days
mean_rain_per_wet_day
max_daily_rain
longest_dry_spell
longest_wet_spell
```

以及每月：

```text
monthly_rainfall
monthly_wet_days
monthly_mean_rain_on_wet_day
monthly_max_daily_rain
```

---

# 十六、年降雨分布验证

分别汇总：

```text
2004–2013 observed
2014–2023 observed
100 synthetic years
```

计算：

```text
mean
SD
CV
median
min
max
P05
P10
P25
P75
P90
P95
```

输出：

```text
annual_rainfall_validation.csv
```

---

# 十七、“正常年”定义必须透明

不要事后挑选“看起来正常”的 synthetic years。

先用 observed data 定义 descriptive normal range，例如同时报告：

```text
observed IQR
observed P10–P90
observed min–max
```

由于 observed 年份总数有限：

```text
不要把 P10/P90 当成精确真实气候概率
```

应明确：

```text
descriptive historical range
```

然后报告：

```text
100 synthetic years 中
多少比例落在 observed IQR
多少比例落在 observed P10–P90
多少比例落在 observed min–max
```

不能为了提高比例重新生成 weather seeds。

---

# 十八、干年 / 正常年 / 湿年

按 synthetic annual rainfall quantiles 描述：

```text
dry synthetic years
normal synthetic years
wet synthetic years
```

同时检查这些 synthetic categories 是否仍能在历史观测范围中找到合理对应。

不要用：

```text
best year
worst year
```

这种管理绩效措辞。

---

# 十九、降雨时间结构验证

仅年总量合理仍不够。

必须验证：

```text
wet-day frequency
rainfall intensity
dry-spell distribution
wet-spell distribution
monthly rainfall seasonality
```

特别检查：

```text
annual total normal
但降雨全部集中在极少数天
```

这种假合理情况。

输出：

```text
rainfall_structure_validation.csv
```

---

# 二十、TMAX / TMIN 验证

按年和月验证：

```text
mean
SD
min
max
P05
P95
```

额外检查：

```text
hot-day frequency
cold-night frequency
TMAX-TMIN relationship
```

阈值优先使用 observed empirical quantiles 做 descriptive comparison。

不基于 validation period 调 WGEN。

---

# 二十一、SRAD 验证

按年/月比较：

```text
mean
SD
P05
P50
P95
min
max
```

检查：

```text
seasonality
extreme values
systematic shift
```

---

# 二十二、变量之间的关系

WGEN 不只应复现单变量边际分布。

至少比较 observed vs synthetic：

```text
RAIN occurrence vs SRAD
RAIN occurrence vs TMAX
TMAX vs TMIN
TMAX vs SRAD
```

以及：

```text
lag-1 autocorrelation
```

对：

```text
TMAX
TMIN
SRAD
wet/dry sequence
```

如果数据允许。

输出：

```text
cross_correlation_validation.csv
serial_correlation_validation.csv
```

---

# 二十三、拟合期与独立验证期必须分开报告

任何表格和图：

必须明确区分：

```text
2004–2013 fitting observed
2014–2023 independent observed
synthetic ensemble
```

禁止把 20 年观测直接混在一起后声称：

```text
independent validation
```

可以额外提供 2004–2023 combined descriptive reference，但必须标记：

```text
descriptive only
```

---

# 二十四、统计检验原则

可以使用：

```text
KS test
Mann–Whitney
Levene/Brown-Forsythe
bootstrap CI
```

但：

```text
不能只看 p-value 决定 PASS/FAIL
```

原因：

```text
observed annual sample size small
synthetic sample size large
```

更应重视：

```text
effect size
distribution overlap
mean/SD/CV
quantiles
seasonality
physical plausibility
```

---

# 二十五、图表

至少输出：

```text
1. annual rainfall distribution
2. annual wet-day count
3. longest dry spell
4. monthly rainfall climatology
5. monthly wet-day climatology
6. monthly TMAX
7. monthly TMIN
8. monthly SRAD
9. rainfall intensity distribution
10. selected correlation diagnostics
```

图表：

```text
清晰标注 fitting / validation / synthetic
单位完整
不使用 PPT
```

---

# 二十六、天气质量最终判定

分三个层次：

## A. Method validity

```text
WGEN parameter fitting implementation correct
```

## B. Engineering validity

```text
full-year WGEN generation reproducible
seeds diverse
physical QC pass
```

## C. Climate validity

```text
synthetic ensemble reasonably represents YC historical climate
```

最终状态：

```text
PASS
PASS_WITH_NOTES
FAIL
```

---

# 二十七、不得过度声称

即使 PASS：

只允许表述：

> synthetic weather reasonably reproduces the statistical characteristics of the observed YC climate represented by the available historical record.

不要声称：

```text
perfect reconstruction
future climate prediction
extreme climate projection
complete long-term climatology
```

---

# 二十八、WGEN 的适用范围记录

必须在报告中明确：

```text
WGEN is used here to represent stochastic variability around the historical YC climate.
```

不是：

```text
future climate scenario generator
```

也不是：

```text
extreme-event generator beyond historical climate
```

---

# 二十九、本轮不处理的内容

禁止：

```text
PPO training
PPO hyperparameter tuning
reward changes
action/observation changes
DSSAT runtime rebuild
coordinate patch
wet-day threshold sensitivity
other sites
```

坐标 warning：

```text
本轮不再处理
```

只要不影响 full-year WGEN generation。

---

# 三十、结果目录

```text
results/yc_wgen_cli_pilot/004_01/
```

建议：

```text
parameter_audit/
├── wgen_parameter_audit.csv
├── parameter_independent_crosscheck.csv
└── parameter_method_summary.json

synthetic_years/
├── seed_1001.csv
├── ...
└── seed_1100.csv

validation/
├── annual_rainfall_validation.csv
├── rainfall_structure_validation.csv
├── temperature_validation.csv
├── srad_validation.csv
├── cross_correlation_validation.csv
├── serial_correlation_validation.csv
└── synthetic_weather_validation_summary.json

figures/
experiment_log.md
```

---

# 三十一、中文实验报告

只生成：

```text
docs/yc_wgen_parameter_audit_and_synthetic_weather_validation.md
```

不制作 PPT/PPTX。

报告至少包括：

```text
1. research question
2. WGEN method
3. historical data
4. parameter audit
5. full-year generation method
6. ensemble design
7. annual rainfall validation
8. rainfall structure
9. temperature
10. SRAD
11. cross/serial dependence
12. fitting vs independent validation
13. limitations
14. final quality decision
15. readiness for PPO
16. next step
17. files changed
18. git status
```

---

# 三十二、参考文献

报告至少引用：

```text
Richardson 1981
Richardson & Wright 1984
Soltani et al. 2000
Soltani & Hoogenboom 2007
DSSAT WGEN/WeatherMan documentation
Wang et al. 2025
```

---

# 三十三、测试

至少包括：

```text
parameter formula tests
168-value independent cross-check
CLI hash preservation
full-year length tests
same-seed reproducibility
different-seed diversity
weather physical QC
validation aggregation tests
```

报告：

```text
tests_run
tests_passed
tests_failed
```

---

# 三十四、Git

本轮 local commit：

```text
test: validate YC WGEN synthetic climate
```

只 stage 本任务文件。

不清理无关工作区。

未经用户明确批准：

```text
git push = NO
```

---

# 三十五、最终终端摘要

必须返回：

```text
=== YC WGEN PARAMETER AUDIT + SYNTHETIC CLIMATE VALIDATION SUMMARY ===

fitting_weather:
fitting_period:
fitting_weather_sha256:

independent_validation_period:

parameter_audit_status:
parameters_checked:
parameter_month_values_crosschecked:
parameter_definition_mismatches:

wet_day_definition:
wet_day_definition_changed: NO

full_year_generation_method:
synthetic_year_count:
weather_seed_range:

same_seed_reproducibility:
different_seed_diversity:
physical_qc:

observed_fitting_annual_rain_mean:
observed_validation_annual_rain_mean:
synthetic_annual_rain_mean:

observed_fitting_annual_rain_range:
observed_validation_annual_rain_range:
synthetic_annual_rain_range:

synthetic_within_observed_IQR_pct:
synthetic_within_observed_P10_P90_pct:
synthetic_within_observed_min_max_pct:

annual_rainfall_status:
rainfall_structure_status:
temperature_status:
srad_status:
cross_correlation_status:
serial_correlation_status:

systematic_bias_detected:

synthetic_climate_status:

ppo_training_run: NO
runtime_environment_modified: NO
wgen_refit_after_validation: NO
validation_data_used_for_fitting: NO
ppt_created: NO

yc_random_weather_data_ready_for_ppo:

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
parameter_audit_status: PASS
synthetic_climate_status: PASS or PASS_WITH_NOTES
yc_random_weather_data_ready_for_ppo: YES
recommended_next_step: 004_02 YC random-weather PPO experiment
```

失败时：

```text
yc_random_weather_data_ready_for_ppo: NO
```

并明确：

```text
是参数方法错误
还是 full-year generation 错误
还是 synthetic climate 质量不合理
```

不能混在一起。
