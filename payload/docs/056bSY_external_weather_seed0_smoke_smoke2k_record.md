# 032_22 五站点前半训练/后半验证自由时序 stress-aware MaskablePPO 批量实验记录

## 结论先说

- 状态：`partial`。
- 算法：MaskablePPO；seed=0；每站点训练 2000 timesteps。
- checkpoint：1000, 2000。
- 本轮不调参、不改奖励、不跨站点迁移。

## 固定年份切分

| station_code | site | year | split |
| --- | --- | --- | --- |
| SYA | SY | 2005 | train |
| SYA | SY | 2006 | train |
| SYA | SY | 2007 | train |
| SYA | SY | 2008 | train |
| SYA | SY | 2009 | train |
| SYA | SY | 2010 | train |
| SYA | SY | 2011 | train |
| SYA | SY | 2012 | train |
| SYA | SY | 2013 | train |
| SYA | SY | 2014 | validation |
| SYA | SY | 2015 | validation |
| SYA | SY | 2016 | validation |
| SYA | SY | 2017 | validation |
| SYA | SY | 2018 | validation |
| SYA | SY | 2019 | validation |
| SYA | SY | 2020 | validation |
| SYA | SY | 2021 | validation |
| SYA | SY | 2022 | validation |
| SYA | SY | 2023 | validation |

## 训练 checkpoint 库存

| station_code | site | train_years | seed | checkpoint_step | run_status | model_path | model_sha256 | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SYA | SY | 2005,2006,2007,2008,2009,2010,2011,2012,2013 | 0 | 1000 | failed |  |  | Traceback (most recent call last):
  File "/workspace/src/run_five_site_half_split_stress_aware_maskableppo_batch_032_22.py", line 220, in train_station
    env = RandomYearEnv(config, env_config, station, train_years, SEED)
  File "/workspace/src/run_five_site_half_split_stress_aware_maskableppo_batch_032_22.py", line 125, in __init__
    first = self._env_for(self.years[0])
  File "/workspace/src/run_five_site_half_split_stress_aware_maskableppo_batch_032_22.py", line 133, in _env_for
    self.envs[year] = base.make_env(
  File "/workspace/scripts/run_sylc_augmented_smoke_056.py", line 72, in make_env
    return old_make(config,env_config,station,year,seed,run_tag,evaluation=evaluation)
  File "/workspace/src/run_free_timing_stress_aware_ppo_dqn_smoke_032_00.py", line 207, in make_env
    base = direct_ppo.make_base_env(env_config, station, year, seed, run_tag, evaluation=evaluation)
  File "/workspace/src/run_all_year_direct_action_safe_ppo.py", line 391, in make_base_env
    return GymDssatWrapper(gym.make("gym_dssat_pdi:GymDssatPdi-v0", **env_args).unwrapped)
  File "/opt/gym_dssat_pdi/lib/python3.10/site-packages/gym/envs/registration.py", line 235, in make
    return registry.make(id, **kwargs)
  File "/opt/gym_dssat_pdi/lib/python3.10/site-packages/gym/envs/registration.py", line 129, in make
    env = spec.make(**kwargs)
  File "/opt/gym_dssat_pdi/lib/python3.10/site-packages/gym/envs/registration.py", line 90, in make
    env = cls(**_kwargs)
  File "/opt/gym_dssat_pdi/lib/python3.10/site-packages/gym_dssat_pdi/envs/dssat_pdi.py", line 114, in __init__
    self.observation, self._state, self.done, self.context = self._get_state()
  File "/workspace/scripts/run_sylc_augmented_smoke_056.py", line 61, in state
    if abs(actual-wanted)>1e-4:raise RuntimeError(f'Weather injection mismatch {token} {var}: {actual} vs {wanted}')
RuntimeError: Weather injection mismatch 2005107 RAIN: 8.800000190734863 vs 0.9
 |
| SYA | SY | 2005,2006,2007,2008,2009,2010,2011,2012,2013 | 0 | 2000 | failed |  |  | Traceback (most recent call last):
  File "/workspace/src/run_five_site_half_split_stress_aware_maskableppo_batch_032_22.py", line 220, in train_station
    env = RandomYearEnv(config, env_config, station, train_years, SEED)
  File "/workspace/src/run_five_site_half_split_stress_aware_maskableppo_batch_032_22.py", line 125, in __init__
    first = self._env_for(self.years[0])
  File "/workspace/src/run_five_site_half_split_stress_aware_maskableppo_batch_032_22.py", line 133, in _env_for
    self.envs[year] = base.make_env(
  File "/workspace/scripts/run_sylc_augmented_smoke_056.py", line 72, in make_env
    return old_make(config,env_config,station,year,seed,run_tag,evaluation=evaluation)
  File "/workspace/src/run_free_timing_stress_aware_ppo_dqn_smoke_032_00.py", line 207, in make_env
    base = direct_ppo.make_base_env(env_config, station, year, seed, run_tag, evaluation=evaluation)
  File "/workspace/src/run_all_year_direct_action_safe_ppo.py", line 391, in make_base_env
    return GymDssatWrapper(gym.make("gym_dssat_pdi:GymDssatPdi-v0", **env_args).unwrapped)
  File "/opt/gym_dssat_pdi/lib/python3.10/site-packages/gym/envs/registration.py", line 235, in make
    return registry.make(id, **kwargs)
  File "/opt/gym_dssat_pdi/lib/python3.10/site-packages/gym/envs/registration.py", line 129, in make
    env = spec.make(**kwargs)
  File "/opt/gym_dssat_pdi/lib/python3.10/site-packages/gym/envs/registration.py", line 90, in make
    env = cls(**_kwargs)
  File "/opt/gym_dssat_pdi/lib/python3.10/site-packages/gym_dssat_pdi/envs/dssat_pdi.py", line 114, in __init__
    self.observation, self._state, self.done, self.context = self._get_state()
  File "/workspace/scripts/run_sylc_augmented_smoke_056.py", line 61, in state
    if abs(actual-wanted)>1e-4:raise RuntimeError(f'Weather injection mismatch {token} {var}: {actual} vs {wanted}')
RuntimeError: Weather injection mismatch 2005107 RAIN: 8.800000190734863 vs 0.9
 |

## 训练年份采样次数

无记录。

## 验证集按站点和 checkpoint 汇总

无记录。

## 逐年验证结果

无记录。

## 解释边界

- 本轮只生成五站点批量数值结果，尚未重建五情景日过程图。
- 若某站点多年动作序列高度相似，这需要后续用日值图和输入敏感性审计解释，不能只凭本轮表格下结论。
- SY 的 recorded_farmer 基线在 032_21 中仍有缺口，因此 SY 与完整四情景比较需要后续补齐 recorded_farmer 后再冻结。
