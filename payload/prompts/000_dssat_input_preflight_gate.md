# 000 DSSAT 输入数据预检查闸门

## 为什么要加这个闸门

本项目已经多次出现“训练/评估代码能跑，但 DSSAT 输入链条条件不一致”的问题。以后所有正式训练、评估、绘图、反事实实验之前，必须先做输入预检查。

这不是科学实验，只是工程质量控制。

## 必须检查什么

1. 数据源路径是否是本轮预注册指定路径；
2. 每个站点直接模板目录下的 `.MZX` 文件清单；
3. `.MZX` 文件哈希和修改时间；
4. treatment 表中 `IC` 是否非 0，且能对应 `*INITIAL CONDITIONS` 块；
5. `IRRIG` / `FERTI` 管理模式是否符合本轮实验要求；
6. 天气 `.WTH` 年份清单和文件哈希；
7. 如果提供上一轮 manifest，则比较哈希是否发生漂移。

## 硬停止规则

出现以下情况时，不允许进入训练或 DSSAT 评估：

- 指定输入根目录不存在；
- 指定站点目录不存在；
- 站点直接目录下没有 `.MZX` 模板；
- treatment `IC=0` 或 IC 指向不存在的初始条件块；
- 管理模式与本轮要求不一致；
- 与锁定 manifest 相比，MZX/WTH 哈希发生变化但未在实验记录中解释。

## 使用方式

示例：

```bash
python src/preflight_dssat_input_gate_000.py \
  --input-root DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual \
  --stations SYA \
  --expected-irrig L \
  --expected-ferti L \
  --task 040_next
```

如果要和旧 manifest 比较：

```bash
python src/preflight_dssat_input_gate_000.py \
  --input-root DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual \
  --stations SYA \
  --expected-irrig L \
  --expected-ferti L \
  --task 040_next \
  --compare-manifest benchmark_results/000_dssat_input_preflight_gate/040_next/tables/input_manifest.csv
```

## 记录要求

每次正式任务记录开头必须写：

- preflight 是否通过；
- input root；
- manifest CSV；
- MZX 哈希；
- WTH 哈希；
- 是否与上一轮 manifest 一致。
