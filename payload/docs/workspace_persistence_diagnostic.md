# 工作区持久性诊断

## 结论

本次独立验证中，工作区表现为稳定：四个 sentinel 在创建它们的 PowerShell 调用、另一轮独立 PowerShell 调用、Docker 容器的两个挂载别名以及 Docker Desktop WSL 的宿主映射中均可见；各层 SHA256 与宿主一致。此前所述“文件反复消失”在本次没有复现，因此不能据此断言历史根因。

workspace_persistence_status = STABLE
root_cause = UNKNOWN_NOT_REPRODUCED
safe_write_root = C:\Users\DELL\gym_workspace\gym_dssat_pdi_bingo\gym-dssat-pdi
container_write_path = /workspace
host_write_path = C:\Users\DELL\gym_workspace\gym_dssat_pdi_bingo\gym-dssat-pdi
recommended_fix = 宿主 PowerShell 使用显式 Windows 项目根；容器内统一使用 /workspace；每次写入前记录 cwd/git root，写入后用独立调用核对绝对路径与 SHA256。

## 环境与路径证据

- 当前 shell 为 Windows PowerShell 7.6.5 Core；两个独立调用的 cwd、Python cwd 与 git rev-parse --show-toplevel 均指向同一项目根。两次 shell PID 分别为 32836 和 7204。
- prompt_02/、src/、docs/、results/ 均存在，解析为项目根下的普通目录，未报告 junction/symlink。
- Docker nifty_taussig 正在运行，pwd=/home/gymusr。docker inspect 显示同一个 Windows bind source 挂载到 /workspace 与 /workspaces/gym-dssat-pdi。两者不是两个项目副本，而是同一源目录的两个挂载别名。容器内 .git 存在，但没有 git 可执行文件，所以容器内无法运行 git rev-parse。
- WSL 列表只有 docker-desktop；其当前路径经 Docker Desktop 的 host mount 指向本项目。没有单独的 Ubuntu/其他用户 WSL 发行版可核验。Windows 侧 C:\\workspace、C:\\mnt、\\\\wsl$ 未找到；PowerShell 下 /workspace、/mnt 也不是宿主目录。容器内的 /workspace、/mnt 则是 Linux runtime 路径，其中 /workspace 为项目 bind mount。
- 本次没有发现 shell 根目录分叉、临时 overlay 写入或 bind mount 未持久化证据。未做项目父目录的全盘副本扫描；检查范围仅限用户列出的路径与实际 runtime 映射。

## Sentinel 复核

四个 sentinel 的 SHA256（Windows host）为：

| 文件 | SHA256 |
|---|---|
| results/workspace_persistence_diagnostic/sentinel_host.txt | a5d7b55c0f467efa879422cd3420033a5b970df1648129c6b23c451a59b08907 |
| prompt_02/_persistence_test_prompt.txt | bf24f38c8321cc459c9049a56aff0b200e1cb1e0eda2f5ce1d1f0e3d49e41275 |
| src/_persistence_test_script.py | 3128bf5a0fcd7f2107ef305b1a2d05a987bc3ec7545b5b3d7a24224606380ca8 |
| docs/_persistence_test_doc.md | 17d89ab529872bb797c7d9b814d33443c14c0066409c20e06f25f0cf7851cacd |

相同 hash 在 Docker 两个挂载别名与 Docker Desktop WSL host mount 中复现。完整路径、size、hash 和层级记录见 [sentinel_hashes.csv](../results/workspace_persistence_diagnostic/sentinel_hashes.csv)。四个 sentinel 保留，未删除。

## 004_16 路径状态

以下路径在本次检查时均存在于 Windows host 和容器 /workspace bind mount；因此当前没有“一个环境存在、另一个环境缺失”的差异：

| 相对路径 | Windows host | Docker /workspace |
| prompt_02/004_16_yc_wgen_weather_reconstruction_and_coverage.md | True | True |
| src/run_004_16_yc_wgen_weather_reconstruction_and_coverage.py | True | True |
| docs/yc_random_weather_004_16_wgen_weather_reconstruction_and_coverage.md | True | True |
| results/yc_random_weather_ppo/004_16_yc_wgen_weather_reconstruction/ | True | True |

## 原始输出与产物

- [environment_paths.txt](../results/workspace_persistence_diagnostic/environment_paths.txt)：按步骤追加的原始命令输出，包括目录/路径检查、Docker/WSL mount、同 shell 与新 shell 的 sentinel 检查，以及 004_16 路径存在性。文件内也保留了两次诊断命令的修正记录。
- [diagnostic_summary.json](../results/workspace_persistence_diagnostic/diagnostic_summary.json)：机器可读结论。
- [sentinel_hashes.csv](../results/workspace_persistence_diagnostic/sentinel_hashes.csv)：各运行层文件大小与 hash。

诊断未运行 PPO、DSSAT 或 WGEN；未修改 AGENTS.md 或已有实验结果；未执行 commit/push。
