# 040_50_sya_lowIC_dap90_gate_ablation_sy2014_multiseed 记录

## 任务目的

040_49只用了seed=0，一次训练看到treatment(gate关)比control(gate开)浇水更少、
更缺水、产量更低，但单个seed无法排除PPO训练本身的随机波动。本任务在同样的
SY2014单年、双臂设计下，重复多个seed，检验这个方向是否稳定出现。

## 边界

- seeds：`[0, 1, 2]`；每个seed训练control/treatment各一次，均只用SY2014一年数据。
- 不改reward、不改离散动作档位、不改PPO超参数，唯一变量是gate开关。
- 不涉及DAP<=30/DAP<=60分段配额。
- 结构性mask改动，按项目预注册习惯需要与027_04同等的重新授权流程。

## 结论先说

- 训练步数：`100000`（所有seed/arm相同）。
- 有效seed数：`3`。
- 灌溉序列在control/treatment之间完全相同的seed数：`0/3`。
- treatment（gate关）产量比control差的seed数：`2/3`。
- treatment（gate关）总灌溉量比control少的seed数：`1/3`。
- 产量差值（treatment-control）均值：`-212.36` kg/ha，标准差：`3084.01`
- 灌溉量差值（treatment-control）均值：`-30.00` mm，标准差：`108.17`

## 逐seed对比表

|   seed | sequences_identical   |   control_irrigation_mm |   treatment_irrigation_mm |   irrigation_mm_delta_treatment_minus_control |   control_yield_kg_ha |   treatment_yield_kg_ha |   yield_delta_treatment_minus_control |   control_max_swfac |   treatment_max_swfac |
|-------:|:----------------------|------------------------:|--------------------------:|----------------------------------------------:|----------------------:|------------------------:|--------------------------------------:|--------------------:|----------------------:|
|      0 | False                 |                     225 |                        75 |                                          -150 |              10895.3  |                 7635.77 |                             -3259.49  |            0.255    |              0.954239 |
|      1 | False                 |                      75 |                       135 |                                            60 |               7635.77 |                10543    |                              2907.25  |            0.954239 |              0.691474 |
|      2 | False                 |                     135 |                       135 |                                             0 |              10684.1  |                10399.3  |                              -284.835 |            0.520078 |              0.850857 |

## 解释边界

- 若多数/全部seed都显示treatment（gate关）灌溉更少、产量更差，说明这条gate在
  当前奖励设计下实际起着“帮policy学会预留水量”的作用，关掉它不是解放了policy，
  反而让它在单年训练下更容易学出偷懒策略；这是有价值的负面结果，应按项目惯例保留。
- 若seed之间结果不稳定（有的相同有的不同、产量差值方向不一致），说明单年训练本身
  方差就很大，gate的净效应暂时无法从这个规模的实验中分离出来，需要更多seed或
  换成多年训练设置才能下结论。
- 本任务仍只在SY2014单年上做，任何结论推广到其它年份/站点或多年训练设置前，
  都需要另开预注册任务验证。
