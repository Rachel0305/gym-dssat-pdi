# 032_22 五站点前半训练/后半验证自由时序 stress-aware MaskablePPO 批量实验记录

## 结论先说

- 状态：`partial`。
- 算法：MaskablePPO；seed=0；每站点训练 2000 timesteps。
- checkpoint：1000, 2000。
- 本轮不调参、不改奖励、不跨站点迁移。

## 固定年份切分

| station_code | site | year | split |
| --- | --- | --- | --- |
| LCA | LC | 2005 | train |
| LCA | LC | 2006 | train |
| LCA | LC | 2007 | train |
| LCA | LC | 2008 | train |
| LCA | LC | 2009 | train |
| LCA | LC | 2010 | train |
| LCA | LC | 2011 | train |
| LCA | LC | 2012 | train |
| LCA | LC | 2013 | train |
| LCA | LC | 2014 | validation |
| LCA | LC | 2015 | validation |
| LCA | LC | 2016 | validation |
| LCA | LC | 2017 | validation |
| LCA | LC | 2018 | validation |
| LCA | LC | 2019 | validation |
| LCA | LC | 2020 | validation |
| LCA | LC | 2021 | validation |
| LCA | LC | 2022 | validation |
| LCA | LC | 2023 | validation |

## 训练 checkpoint 库存

| station_code | site | train_years | seed | checkpoint_step | run_status | model_path | model_sha256 | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LCA | LC | 2005,2006,2007,2008,2009,2010,2011,2012,2013 | 0 | 1000 | failed |  |  | Traceback (most recent call last):
  File "/workspace/src/run_five_site_half_split_stress_aware_maskableppo_batch_032_22.py", line 221, in train_station
    model = MaskablePPO(
  File "/workspace/src/run_155LC_lca_lowIC_dual_branch_weather_reader_smoke2k.py", line 99, in __init__
    super().__init__(policy, env, *args, **kwargs)
  File "/home/gymusr/.local/lib/python3.10/site-packages/sb3_contrib/ppo_mask/ppo_mask.py", line 139, in __init__
    self._setup_model()
  File "/home/gymusr/.local/lib/python3.10/site-packages/sb3_contrib/ppo_mask/ppo_mask.py", line 145, in _setup_model
    self.policy = self.policy_class(  # type: ignore[assignment]
  File "/home/gymusr/.local/lib/python3.10/site-packages/sb3_contrib/common/maskable/policies.py", line 99, in __init__
    self.features_extractor = self.make_features_extractor()
  File "/opt/gym_dssat_pdi/lib/python3.10/site-packages/stable_baselines3/common/policies.py", line 120, in make_features_extractor
    return self.features_extractor_class(self.observation_space, **self.features_extractor_kwargs)
  File "/workspace/src/run_155LC_lca_lowIC_dual_branch_weather_reader_smoke2k.py", line 48, in __init__
    raise ValueError(f"155LC expected {expected}=25+12 observation values, got {total_dim}")
ValueError: 155LC expected 37=25+12 observation values, got 38
 |
| LCA | LC | 2005,2006,2007,2008,2009,2010,2011,2012,2013 | 0 | 2000 | failed |  |  | Traceback (most recent call last):
  File "/workspace/src/run_five_site_half_split_stress_aware_maskableppo_batch_032_22.py", line 221, in train_station
    model = MaskablePPO(
  File "/workspace/src/run_155LC_lca_lowIC_dual_branch_weather_reader_smoke2k.py", line 99, in __init__
    super().__init__(policy, env, *args, **kwargs)
  File "/home/gymusr/.local/lib/python3.10/site-packages/sb3_contrib/ppo_mask/ppo_mask.py", line 139, in __init__
    self._setup_model()
  File "/home/gymusr/.local/lib/python3.10/site-packages/sb3_contrib/ppo_mask/ppo_mask.py", line 145, in _setup_model
    self.policy = self.policy_class(  # type: ignore[assignment]
  File "/home/gymusr/.local/lib/python3.10/site-packages/sb3_contrib/common/maskable/policies.py", line 99, in __init__
    self.features_extractor = self.make_features_extractor()
  File "/opt/gym_dssat_pdi/lib/python3.10/site-packages/stable_baselines3/common/policies.py", line 120, in make_features_extractor
    return self.features_extractor_class(self.observation_space, **self.features_extractor_kwargs)
  File "/workspace/src/run_155LC_lca_lowIC_dual_branch_weather_reader_smoke2k.py", line 48, in __init__
    raise ValueError(f"155LC expected {expected}=25+12 observation values, got {total_dim}")
ValueError: 155LC expected 37=25+12 observation values, got 38
 |

## 训练年份采样次数

| station_code | year | episode_count |
| --- | --- | --- |
| LCA | 2005 | 0 |
| LCA | 2006 | 0 |
| LCA | 2007 | 0 |
| LCA | 2008 | 0 |
| LCA | 2009 | 0 |
| LCA | 2010 | 0 |
| LCA | 2011 | 0 |
| LCA | 2012 | 0 |
| LCA | 2013 | 0 |

## 验证集按站点和 checkpoint 汇总

无记录。

## 逐年验证结果

无记录。

## 解释边界

- 本轮只生成五站点批量数值结果，尚未重建五情景日过程图。
- 若某站点多年动作序列高度相似，这需要后续用日值图和输入敏感性审计解释，不能只凭本轮表格下结论。
- SY 的 recorded_farmer 基线在 032_21 中仍有缺口，因此 SY 与完整四情景比较需要后续补齐 recorded_farmer 后再冻结。
