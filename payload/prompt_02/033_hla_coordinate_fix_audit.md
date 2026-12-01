# 033 HLA FIELD 坐标传递审计与修复方案设计

任务目标：
审计 HLA runtime WGEN smoke 中发现的 FIELD 坐标未传递问题。

重点检查：
1. HLA FileX/MZX 中 FIELD 坐标来源；
2. YC 与 HLA 坐标配置差异；
3. Gym-DSSAT/PDI 从 FileX 到 DSSAT48.INP 的传递链；
4. 坐标丢失发生位置；
5. 最小修复方案。

禁止：
- 修改正式 HLA 文件；
- 修改历史实验；
- 运行 PPO；
- 进行天气增强训练。

允许：
- 只读审计；
- 独立副本验证。

输出：
docs/hla_coordinate_fix_audit_033.md

results/hla_coordinate_audit_033/
- coordinate_trace.csv
- yc_hla_coordinate_compare.csv
- final_gate.json

最终回答：
1. HLA坐标在哪里丢失？
2. YC为什么可以传递？
3. 是否需要修改FileX模板？
4. 是否需要修改wrapper？
5. 修复是否影响已有实验？

停止条件：
完成坐标链审计和修复方案后停止。
