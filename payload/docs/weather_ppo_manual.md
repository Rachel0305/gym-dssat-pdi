# 手动配置：天气增强＋天气预报＋PPO

## 只需要修改这两个位置

1. `configs/weather_ppo_manual.json`：训练参数、随机种子、步数、输入目录及输出实验名。
2. `training_inputs/weather_ppo/SY`、`HL`、`LC`、`FQ`、`YC`：可编辑的站点输入副本，原研究输入未改动。

每个输入文件夹根目录放置对应MZX管理/初始条件模板、`SOIL.SOL`、`MZCER048.CUL`和逐年WTH。子目录中的旧实验不会作为本次输入复制。

修改土壤初始含水量、初始硝态氮或铵态氮，通常编辑MZX的`*INITIAL CONDITIONS`分层字段（如SH2O、SNH4、SNO3）；修改土壤物理属性则编辑`SOIL.SOL`。实际使用的模板名在JSON的`sites.站点.template_file`中。代码会重设模拟年份、播期及管理接口，初始条件数值来自你的模板。初始条件生效还需要模板的模拟选项正确启用对应IC层级；修改后先跑smoke并检查rendered_inputs中的实际模板。

若使用其他副本，只改`sites.站点.input_dir`即可。路径可以是项目相对路径，或位于本项目内的绝对路径。每次运行都会冻结根目录输入文件，并记录SHA256；运行开始后修改源文件不影响已开始的实验。要使用新输入，换新的`experiment_name`或`--run-name`。

## 配置示例

```json
"experiment_name": "joint_ppo_trial01",
"seeds": [0],
"total_timesteps": 100000,
"smoke_timesteps": 2000,
"recovery_interval": 1008,
"ppo": {
  "learning_rate": 0.0003,
  "gamma": 1.0,
  "gae_lambda": 1.0,
  "n_steps": 144,
  "batch_size": 144,
  "n_epochs": 5,
  "ent_coef": 0.01,
  "clip_range": 0.2,
  "net_arch": [64, 64]
}
```

折扣参数拼写为`gamma`。`net_arch`会转换成策略网络的policy_kwargs；其余ppo字段直接传给MaskablePPO，可增加`vf_coef`、`max_grad_norm`、`target_kl`等受该版本支持的构造参数。CPU固定单线程，环境串行。

`seeds`是策略搜索种子列表，例如`[0,1,2]`会逐个运行；不是跨种子泛化声明。可用命令行`--seed 3`只跑某个种子。

PPO按完整rollout更新，默认100000请求步数实际训练100080步。`n_steps`变更也会改变这个取整结果。batch_size建议整除n_steps。恢复测试需要至少两个rollout，smoke步数应大于n_steps。

## 使用方法

使用现有Docker容器`nifty_taussig`和`/opt/gym_dssat_pdi/bin/python`，不安装系统软件。先手动启动Docker Desktop。以下均在项目根目录PowerShell运行：

```powershell
# 单站点联合方法smoke，同时做实际中断恢复与等价性检查
python scripts/weather_ppo.py --site SY --mode smoke

# 训练SY：先检查smoke/恢复，通过后才100K，最后评价2014—2023
python scripts/weather_ppo.py --site SY --mode train

# 五站点顺序运行
python scripts/weather_ppo.py --site all --mode train

# 只跑指定种子；不要与同一实验的其他命令并行
python scripts/weather_ppo.py --site LC --seed 2 --mode train

# 使用其他参数文件和新的实验名
python scripts/weather_ppo.py --config configs/weather_ppo_manual.json --run-name trial02 --site YC --mode train

# 中断后继续同一实验的正式训练
python scripts/weather_ppo.py --site SY --mode resume

# 仅准备/冻结配置和输入，不训练
python scripts/weather_ppo.py --site all --mode prepare
```

不需要单独启动内存监控，入口会自动刷新主机内存遥测。保留命令窗口；stdout/stderr保存在实验logs目录。内存不足时自动等待，运行中的DSSAT在安全检查点暂停，不将暂停报告成训练完成。

Ctrl+C请求在rollout边界保存并停止；如果30秒内无法响应，则终止该实验自己的容器进程，已完成的恢复包保留。中断训练尚未产生任何完整恢复包时，不能续训；请保留失败目录并用新实验名重试。恢复命令使用冻结配置和输入，不使用后来改过的源文件。

## 方法是什么

只有`joint`方法：每个episode从训练年份和降雨情景中抽样，同一份WTH实际驱动DSSAT，并提供给PPO未来七天预报摘要。预报为理想预报，不是独立数值天气预报产品。增强只修改训练年份的阶段性降雨，温度和辐射保留；这是降雨情景增强，不称为WGEN。验证用原始天气，且不增强验证年份。

原有奖励、动作安全约束与16种水氮联合动作保持项目既有实现。修改它们不属于本次调参接口。

## 输出和恢复包

根目录：`results/weather_ppo_manual/实验名/`。

- `user_config.json` / `effective_plan.json`：实际配置。
- `inputs/` / `source_inputs.json`：输入快照与哈希。
- `code/` / `source_code.json`：入口代码快照与哈希。
- `weather/站点/`：实际生成的增强WTH、原始WTH及manifest。
- `runs/站点/joint/seedN/smoke`、`recovery_test`、`formal`：分阶段结果。
- `training_steps.jsonl`：逐步日期、动作、水氮、奖励及观测。
- `episodes.jsonl`：episode对应的年份、增强类别与天气哈希。
- `ppo_optimization_metrics.csv`：approx_kl、entropy、clip_fraction、value_loss、explained_variance等。
- `sb3_session_*`：SB3原生CSV、JSON日志。
- `recovery/step_N/`：模型、优化器、Python/NumPy/Torch随机状态、年份与天气抽样状态、当前季节动作、Monitor统计、最后观测及文件校验和。
- `recovery_equivalence.json`：只有实际中断恢复后的模型参数和全程动作/奖励/天气序列与不中断测试完全一致时才生成通过记录。
- `formal/evaluation/`：原始验证年份的逐日管理动作、Summary.OUT、产量、灌溉、施氮、PFP_N；存在精确ETCP时计算WP_ET。

恢复只能读取本项目自己生成、可信的pickle包。COMPLETE和校验和齐全才视为完整恢复包。程序不会将旧结果覆盖为新结果；改配置请更换实验名。
