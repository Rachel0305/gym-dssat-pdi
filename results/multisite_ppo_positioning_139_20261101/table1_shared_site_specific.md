# Table 1. Shared and site-specific components of the PPO training framework

|项目|一致性判定|实际发现|证据|
|---|---|---|---|
|PPO实现|所有站点相同（已核对模块；精确contrib版本未全确认）|80个H/A归档checkpoint均记录maskable policy模块；SB3 2.8.0|checkpoint_metadata_audit.csv:policy_module,sb3_version|
|Policy/Value隐藏层|所有站点相同|net_arch=[64,64]；全模型输入层尺寸不同，不等于相同参数数量|checkpoint_metadata_audit.csv:policy_kwargs,observation_dim|
|学习率|所有站点相同|0.0003；未据最终值推断从未进行过开发调参|checkpoint_metadata_audit.csv:learning_rate|
|gamma / gae_lambda|所有站点相同|1.0 / 1.0|checkpoint_metadata_audit.csv|
|clip_range / entropy coefficient|所有站点相同|0.2 / 0.01|checkpoint_metadata_audit.csv|
|batch size / rollout长度|所有站点相同|144 / 144|checkpoint_metadata_audit.csv|
|n_epochs / vf_coef / max_grad_norm|所有站点相同|5 / 0.5 / 0.5|checkpoint_metadata_audit.csv|
|优势归一化|所有站点相同|normalize_advantage=True；不能混同观测归一化|checkpoint_metadata_audit.csv|
|训练步数|所有站点相同（归档值）|num_timesteps=100000；并非相同episode数量；续训合并为同一seed|checkpoint_metadata_audit.csv|
|checkpoint规则|共享报告规则；预先冻结程度暂时无法全确认|均使用100K；有25K/50K/75K等中间检查，不据此证明测试集从未参与开发|2V02/MODEL_REGISTRY.csv:checkpoint；configs/046_10*.json等|
|reward函数及权重|共享设计/继承链有证据；逐运行完全一致暂时无法确认|YC快照：yield .158, water cost 1.1, N cost 1.58,水/氮胁迫缓解10/5,scale .001；040_28另减50×max(SWFAC−.05,0)×scale|results/yc_random_weather_ppo/004_03/training_verified/historical/ppo_seed_0/training_config.json；src/run_sya_lowIC_ppo_i240_swfac_guardrail_reward_040_28.py:7,83；2V02/docs/hl_fq_8seed_cross_site_policy_check.md|
|observation空间|部分站点不同|历史/增强SY25、HL24、LC26、YC22、FQ23维；尚未逐字段语义同一性认证|checkpoint_metadata_audit.csv:observation_dim|
|action空间|共享离散设计|Discrete16；I=[0,15,30,45] mm×N=[0,40,80,120] kg/ha；运行安全遵循仍需结合既有日志|checkpoint_metadata_audit.csv:action_n；configs/046_10,051_00,053_00,054_00；YC training_config|
|状态归一化|共享关闭设计；全部运行wrapper未单独认证|四站raw-observation runner明确禁用；YC快照observation=false,vecnormalize=false；reward scale不是VecNormalize|src/run_sya_ppo_configured_046_02.py及各站runner；YC training_config|
|seed数量及设置|所有站点相同的标签设计|每站每路线0—7；H/A模型80个独立身份；同数字不等于配对|2V02/MODEL_REGISTRY.csv；075 model_registry_verification.json|
|训练天气年份|部分站点不同|H：SY/LC/FQ 2005—2013；HL/YC 2004—2013；本轮沿用冻结来源，不重审天气|configs/046_10,051_00,053_00,054_00；YC training_config；既有天气来源表|
|训练天气采样|部分站点/路线不同|历史年份池、SY/LC外部增强、HL/FQ生成池、YC随机天气路线；共享池/调度不可算独立气候重复|docs/2026-10-31_section32_weather_distribution_analysis.md；2V02/docs/sylc_external_weather_060_execution.md|
|安全约束|共享设计；实际输出存在已记录例外|总I240、总N250、DAP30/60/90上限75/150/195mm、灌施分别7日；HL seed5记录6日N间隔，不能把声明当完全执行认证|2V02/docs/hl_fq_8seed_cross_site_policy_check.md；YC training_config|
|土壤/品种/播种日|各站点独立设置|站点土壤层剖面、品种和物候播种日；差异属于农业环境，不等于PPO优化器调参|DSSAT_auto_validation/multisite_new_cultivar_inputs_013*/站点/*.MZX；src站点runner|
|初始化条件|部分站点不同|SY/FQ originIC，HL/LC lowIC；YC按既有低IC配置链；不把土壤初态差异归因算法|四站配置input_profile；YC继承记录|
|完整软件/环境合同|暂时无法确认全部一致|checkpoint未保存完整simulator/runtime身份；本轮不作五站×三路线完全同合同认证|results/three_route_results_126_20261027/report_zh.md|