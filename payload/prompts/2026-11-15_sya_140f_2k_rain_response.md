# SYA 140F 2,000 步降雨预报响应审计

复用 seed 0 的 2,000 步 checkpoint，选用预先指定的首个验证年 2014。单环境、CPU 单线程，只回放一次原策略以采集决策状态。

对每个状态保持当日观测、动作掩码、温度和辐射一致。比较历史实况模拟的完美预报、未来七天无雨、未来第 1 天 30 mm 且其余六天无雨。替换后的分支只做推理。记录灌溉概率、贪心灌溉量、预报日期及可灌溉样本数。

输出逐日 CSV 和汇总 JSON。结果用于判断输入响应，不作稳产或节水收益估计。

## 执行记录

- 首次启动缺少 sb3_contrib。已将与当前 SB3 匹配的 2.7.1 装到项目内 tmp/sya_140f_deps。
- 单线程重试成功加载 checkpoint。环境初始化因缺少 gym_dssat_pdi 失败，未采集决策状态。
- 在可运行该项目 DSSAT 环境的 Python 中执行 `python src/audit_sya_140f_2k_rain_response.py results/sya_140f_2k_rain_response_retry1`。输出目录必须为新目录。

- 在现有 DSSAT 容器中使用 /opt/gym_dssat_pdi/bin/python 单线程重试成功。结果见 results/sya_140f_2k_rain_response_retry1。144 个状态中 84 个允许灌溉，替换降雨预报后确定性灌溉档位变化 0 次。
