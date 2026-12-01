# YC Formal DQN Config Freeze

冻结日期：`2026-09-11`

本轮只完成正式 DQN 训练前的配置、预算、seed、checkpoint、训练年份调度和评估口径冻结。没有启动正式 YC DQN training，没有执行 25K/50K/75K/100K 训练，没有进行 PPO-vs-DQN 比较，也没有根据 YC reward/yield 调参。

## Final verdict

`READY_FOR_FORMAL_DQN_TRAINING`

`Proceed to formal 3-seed DQN training: YES`

这里的 `YES` 表示科学配置已经在看到任何正式 YC DQN 结果之前冻结。当前 029 core 对正式网络和部分训练 schedule 仍需要下一轮完成工程参数接线并先做对应的低成本验证；这不是未决科学参数，也不授权本轮启动训练。

## 1. 031_13 / 031_15 literature 标签核对

结论是：**不是完整 literature config match，而是 partial match**。

- `031_13` 与 `031_15` 的共同 DQN 配置确实逐项包含 `learning_rate=1e-5`、`gamma=0.99`、`batch_size=1024`、`net_arch=[256,256,256]`，并使用 epsilon-greedy exploration family；这些与本 prompt 已核实的 Balderas et al. 2025 明确值相符。
- 论文明确值只覆盖上述核心项目和 exploration family。论文没有为本项目所需的 replay capacity、learning starts、update schedule、target sync、epsilon 数值 schedule、weight decay、gradient clip、loss、device 等提供可据此填入的完整参数集合。
- `031_13` 是 `5000` env steps 的 SYA2014 三种子历史 run，`031_15` 是 `100000` env steps 的 SYA2014 seed0 run；两者的总训练步数不同，因此不能把 `031_13/031_15` 叫成完整同一 literature config。
- 两个 historical config 的 action grid 是 `[0,6,12,18,24] × [0,40,80,120,160]`，reward 是 literature ncost2x 路径，不是当前 YC 226 smoke 已验证的 16-action / current PPO wrapper contract。因此只复用 DQN algorithmic hyperparameter provenance，不复用其科学契约。

逐项结果见 [yc_dqn_literature_config_crosscheck.csv](../results/yc_dqn_literature_config_crosscheck.csv)。论文未明确的项目没有被硬写成 literature value。

## 2. Formal scientific contract

Formal DQN 继续使用 226 smoke PASS 的 YC contract：

- Site/station：`YC/YCA`；input profile：`lowIC`；cultivar：`my_data/MZCER048.CUL`；source MZX：`DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/YC/CNYC0801.MZX`。
- Train years：`2004–2013`；validation years：`2014–2023`。
- Observation：当前 raw daily observation，22 维，no normalization，no forecast；flattened `sw[0]...sw[5]` 字段顺序已冻结。
- Actions：I `[0,15,30,45]` mm × N `[0,40,80,120]` kg/ha，共 16 个 row-major joint actions。
- Safety/mask：daily cap、7-day minimum interval、DAP windows、I staged caps `75/150/195/240`、late reserve `45` 和 N season cap `250` 均保持 226 smoke 的当前 wrapper 逻辑。
- Reward：直接复用 current `LateIrrigationReserveMaskWrapper` 的 040_28/040_36 chain；不复制、不调节、不重写 reward。
- 不引入 weather augmentation / G×E，不改变 observation、reward、action space 或 mask/safety contract。

证据入口：[226 smoke reference contract](../experiments/226_yc_dqn_adapter_smoke/configs/yc_dqn_smoke_reference_contract.json) 和 [226 smoke report](../experiments/226_yc_dqn_adapter_smoke/docs/yc_dqn_adapter_smoke_report.md)。

## 3. Formal DQN hyperparameters and provenance

### Tier A: explicit paper values

冻结为：

- `learning_rate=1e-5`
- `gamma=0.99`
- `batch_size=1024`
- `network=[256,256,256]`
- exploration family：`epsilon-greedy`

这些值来自本 prompt 已核实的 Balderas et al. 2025 明确报告值，而不是当前 YC 结果反推。论文没有明确报告的参数没有被标记为 literature。

### Tier B: common historical project values

`031_13` 与 `031_15` 共同给出并且代码含义明确的值冻结为：

- replay capacity `100000`
- learning starts `1024`
- train frequency `4` env steps
- gradient steps `1` per update
- target sync `120` env steps
- epsilon `1.0 -> 0.0`，linear，`exploration_fraction=1.0`
- epsilon after decay `0.0`
- weight decay `0.001`
- gradient clip `10.0`

工程条件 `learning_starts >= batch_size` 在这里是 `1024 >= 1024`，满足要求；没有因为“更容易训练”擅自改变它。

### Tier C: algorithm/default/engineering values

- activation：`ReLU`，跟随现有 029 local QNetwork；不是 paper claim。
- optimizer：`Adam`；现有 029 core 明确使用 Adam，031 runner 没有显式替换 optimizer class。
- loss：`smooth_l1_huber`，跟随现有 029 `train_step`；不是 paper claim。
- replay sampling：现有 029 `MaskReplayBuffer` 的 uniform with replacement 行为显式记录。
- Double DQN：`false`；当前 029 target-max 实现不是 Double-DQN 变体。
- device：`cpu`，作为工程选择固定，以控制内存并保持可复现；不是依据 YC 结果选择。

完整冻结表见 [yc_dqn_formal_hyperparameter_freeze.csv](../results/yc_dqn_formal_hyperparameter_freeze.csv)，所有行 `locked_before_formal_training=True`。

## 4. Epsilon schedule

Formal config 不留下 runtime default：

```text
epsilon_start = 1.0
epsilon_end = 0.0
decay_type = linear
decay_duration = 100000 env steps
decay_fraction = 1.0
epsilon_after_decay = 0.0
```

`031_13` 的 1.0 fraction 对应其 5000-step historical run；formal 不采用 5000，而是固定 100000 env steps per seed。Balderas 论文的 `4000 episodes` 是论文自己的训练预算，不转换成也不替代本项目的 env-step budget。

## 5. Replay/update/network/optimizer freeze

以下项目全部显式写入 [formal config](../configs/yc_mask_aware_dqn_formal_227_00.json)：

```text
replay_capacity = 100000
learning_starts = 1024
batch_size = 1024
train_frequency = 4 env steps
gradient_steps_per_update = 1
target_sync_frequency = 120 env steps
network = [256, 256, 256]
activation = ReLU
optimizer = Adam
learning_rate = 1e-5
weight_decay = 0.001
loss = smooth_l1_huber
gradient_clip_norm = 10
device = cpu
```

当前 `src/mask_aware_dqn_029.py` 的 QNetwork 代码固定为 smoke 用的 `obs -> 32 -> 32 -> action`，构造函数也没有完整暴露 network/weight decay/train-frequency/target-frequency 参数。因此下一轮训练前需要做参数接线或独立 formal runner 适配：只能把本冻结文件中的值传入，不得换成另一组“可能更好”的值。这属于工程 parameter plumbing，不是科学契约修改，也不是 unresolved parameter。

## 6. Training data scheduling

Formal DQN 与当前 Original PPO 共享同一 training-domain contract：

- pool：`2004–2013`。
- 每次 episode reset 从 train-year pool 均匀随机抽取一个年份，with replacement；使用 032_22 `RandomYearEnv` 风格的 seed-controlled RNG。
- 这不是预先打乱一个固定列表：`shuffled=false`；有限 100K budget 内的逐年 episode count 不强制相等，因此只能称为“in expectation balanced”。
- episode 在单一年份 crop season 内完成；year boundary 发生在 episode reset，不跨年份连续 transition。
- seed 控制 year sampling、epsilon exploration、replay sampling 和 network initialization 等随机源。
- 不加入额外 weather augmentation。

调度证据来自 `src/run_five_site_half_split_stress_aware_maskableppo_batch_032_22.py` 的 `RandomYearEnv`；当前 formal 只复用其年份域/边界原则，不复制 PPO 算法。

## 7. Formal evaluation protocol

对每个 seed 和每个 checkpoint `25K/50K/75K/100K`，validation 固定为 `2014–2023`，并使用：

- `epsilon=0`
- deterministic masked-greedy
- 同一 action mask、同一 safety wrapper、同一 reward chain
- 同一 validation year list
- yield、irrigation、nitrogen、`PFP_N`、`WP_ET` 以及 pipeline 能一致计算时的 `NUE`

`WP_ET` 必须来自 `Summary.OUT/ETCP` 一致 replay；不能从 daily CSV 直接推断。失败 seed、失败 checkpoint 和对应 logs 也必须保留，不得删除后重跑替换。

## 8. Formal output protocol

未来正式输出根固定为：

```text
benchmark_results/227_00_yc_mask_aware_dqn_formal/
  seed_0/
  seed_1/
  seed_2/
```

每个 seed 固定保留 `25K/50K/75K/100K` checkpoint、training provenance/log、validation daily logs、summary、action distribution/sequence、config snapshot 以及可用的 git/code hash。失败 seed 同样保留。

## 9. Seed alignment

Formal seeds 固定为 `[0,1,2]`：

- PPO seed0：`benchmark_results/055_00_yca_lowIC_expanded_action_maskableppo/055_00_run_manifest.json`。
- PPO Original seed1：`experiments/222_yc_v1_three_seed_confirmation/logs/original_seed1_formal_status.json`。
- PPO Original seed2：`experiments/222_yc_v1_three_seed_confirmation/logs/original_seed2_formal_status.json`。

这些记录共同显示 YC Original PPO 的正式 seed IDs 为 `0/1/2`；因此没有把 DQN seed 改成另一个集合，也没有 cherry-pick 某个结果。

## 10. Prompt questions 1–12

1. `031_13/031_15` 是否完整匹配 Balderas 2025？**否，partial match**；明确报告的核心值匹配，但其余参数未由论文完整报告，且 historical scientific contract 不同。
2. 哪些参数来自论文明确报告？**learning rate、gamma、batch size、network `[256,256,256]`、epsilon-greedy family**。
3. 哪些只是历史项目值？**replay、learning starts、train/update/target schedule、epsilon numeric schedule、weight decay、gradient clip**。
4. 哪些来自算法默认/现有 core？**ReLU、Adam、smooth-L1/Huber、uniform-with-replacement replay 语义、standard masked DQN（非 Double-DQN）**。
5. 是否存在 unresolved 参数？**没有科学参数 unresolved**；当前 core 的参数接线是已知的工程适配项。
6. training budget 是否固定 100K/seed？**是，100000 env steps per seed**。
7. seeds 是否与 PPO 对齐？**是，`[0,1,2]`**。
8. checkpoints 是否固定？**是，`[25000,50000,75000,100000]`，正式汇报 checkpoint 为 100000**。
9. train/validation 年份是否固定？**是，2004–2013 / 2014–2023**。
10. deterministic masked-greedy evaluation 是否固定？**是，epsilon=0、masked greedy、同 wrapper、同 validation years**。
11. 是否在看到 formal YC DQN 结果前完成冻结？**是；本轮没有 formal YC DQN 结果被读取或产生**。
12. 是否允许进入正式训练？**是，但下一轮必须先完成已列明的工程参数接线/低成本验证；本轮已停止且没有启动训练**。

## 11. Freeze artifacts

- [formal config](../configs/yc_mask_aware_dqn_formal_227_00.json)
- [literature crosscheck](../results/yc_dqn_literature_config_crosscheck.csv)
- [formal hyperparameter freeze](../results/yc_dqn_formal_hyperparameter_freeze.csv)
- [freeze manifest](../results/yc_dqn_formal_config_manifest.json)

冻结 manifest 明确记录：`all_formal_hyperparameters_explicit=true`、`all_hyperparameters_have_provenance=true`、`unresolved_parameters=[]`、`formal_training_performed=false`、`adapter_contract_unchanged=true`。
