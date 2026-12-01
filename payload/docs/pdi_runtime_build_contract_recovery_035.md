# 035 PDI runtime 源码与构建合同恢复审计

## 结论

**尚不能安全地隔离重建与现有 Gym-DSSAT/PDI 兼容的 `dscsm048`；不能进入 036 编译与 IPFLD 补丁 A/B。** 035 在项目内找到了更具体的历史包版本和二进制编译路径线索，但未找到与该版本相符的完整 PDI-enabled native 源码、hooks、依赖与构建脚本。机器门禁为 `runtime_source_match_status=MATCH_PARTIAL`、`build_contract_status=BLOCKED_MISSING_SOURCE`、`candidate_for_isolated_rebuild=false`，见[最终门禁](../results/pdi_build_contract_035/final_gate.json)。

## 访问边界和证据时态

项目 `AGENTS.md` 要求**只读写项目目录**。035 prompt 提议只读访问容器 `/opt`、安装包元数据和 Docker 环境，同时写明若与 `AGENTS.md` 冲突便不越界。因此本轮没有直接访问这些项目外位置；所有关于当前安装环境的数字均明确标记为**项目内保存的历史检查结果**，不能当作 2026-10-08 的实时复核。项目内按文件名和相关 Git 历史搜索了 `dscsm048`、`run_dssat`、`ipexp.for`、`CSM.for`、CMake/Make、Dockerfile、PDI/ZMQ 和构建记录，未找到完整 native PDI 源树或构建脚本。没有做无边界磁盘扫描，也没有读取 shell history。索引见[证据表](../results/pdi_build_contract_035/evidence_index.csv)。

## 1. 真正运行入口及身份

历史 Python 包快照中的 `DssatPdi._launch_client` 调用 `run_dssat C fileX.MZX <experiment_number>`；`_get_sockets_` 使用 `zmq.PAIR`，并让本地 native 进程连接。项目保存的 29 字节启动脚本内容是 `/opt/dssat_pdi/dscsm048 "$@"`。因此**历史启动链**为 `gym_dssat_pdi` → `/opt/dssat_pdi/run_dssat` → `/opt/dssat_pdi/dscsm048`。当前文件是否为软链接、最终 resolved path、mtime 未在项目证据中记录，不能声称已核实。

003_06_07_01 的历史运行清单和 004_22 的独立历史源门禁都记录 native SHA-256 `a0714e0fe7cdc6dc62114647142d202286ed37fa2e4dfcded6e0a8b1c08637d5`；前者记录大小 10,630,088 字节；`INFO.OUT` 的模型标识为 `4.8.0.024`。004_22 的 `dpkg-query` 输出记录安装包 `dssat-pdi 4.8.0.24+2~a4ae650-1`。其二进制字符串含 `/home/gymdev/gym_dssat_pdi/dssat-pdi-4.8.0.24+2~a4ae650/...` 源码路径和 `.gnu_debuglink` 节区信息，这是历史编译来源线索。004_22 同时证明目标源码目录当时**不存在**。当前 binary 的 SHA、动态库依赖、PDI/ZMQ symbol、mtime 和软链接状态均未实时读取，详见[身份记录](../results/pdi_build_contract_035/runtime_identity.json)与[依赖表](../results/pdi_build_contract_035/runtime_dependencies.csv)。

## 2. Python 包来源

003_06_07_01 历史包清单记录实际 import 为 `gym-dssat-pdi==0.0.5`，安装路径 `/opt/gym_dssat_pdi/lib/python3.10/site-packages`，并保存了 Python wrapper 源码 SHA-256。项目 `requirements.txt:9` 却声明 `gym-dssat-pdi @ file:///home/gymdev/gym_dssat_pdi/gym-dssat-pdi-0.0.9`；这是**依赖声明**，不证明安装版本。当前 `pip show`、`direct_url.json`、wheel/editable 类型、RECORD、Python 包源仓库/commit 均未在项目证据中闭合。Python 的 `zmq` import 也不能推导 native 的链接方式。见[Python 包来源表](../results/pdi_build_contract_035/python_package_provenance.csv)。

## 3. Native 源码、匹配程度与构建工具

项目内有官方上游 `v4.8.0.24` 的 `InputModule/ipexp.for`、`CSM.for` 和 `CMakeLists.txt` 选定文件，官方提交记录为 `caaa55c6bee21aa894b325b67dad7ccacb05295b`。这些文件说明标准 CSM 构建目标也叫 `dscsm048`，但不是 `+2~a4ae650` PDI 包的完整源树。项目内未找到 native PDI/ZMQ hooks、protocol 实现、包 patchset、build system 的 PDI 修改、源树到二进制哈希的构建记录。004_22 在 `/home/gymdev`、`/opt/dssat_pdi`、`/usr/src` 的历史限定搜索也未找到预期 `WGEN.for`/`DailyWeatherCheck` 源码；此历史结果不代替今天的实时搜索。[源码树清单](../results/pdi_build_contract_035/native_source_tree_inventory.csv)列出可核对的每项。

版本号、包修订串、目标名和嵌入的源码路径将历史二进制范围缩小到 `4.8.0.24+2~a4ae650` 家族，但没有任何**匹配源码内容**或 build log 证明项目保存的上游 `ipexp.for` 就是这台 PDI 二进制编译时的文件。故标记 `MATCH_PARTIAL`，不标记 `MATCH_CONFIRMED` 或可重建兼容分支。[源码对应评估](../results/pdi_build_contract_035/runtime_source_match.json)列出缺口。

003_06_07_02 的历史构建审计记载主机与容器均无 gfortran/CMake/Make/Ninja，容器只有 `gcc` 路径。这些只是当时状态，035 未重新探测。实际安装版 Fortran 编译器及 flags、native ZeroMQ 依赖、Fortran binding、include/link flags、PDI feature flags 均未知。[工具链表](../results/pdi_build_contract_035/toolchain_inventory.csv)及[恢复配方](../results/pdi_build_contract_035/recovered_build_recipe.md)把未知处逐项标出。标准上游 CMake 提示不能代替 PDI 包的构建命令，本轮没有猜测选项。

## 4. 容器与历史安装痕迹

004_22 保存的 `docker inspect` 摘要记载容器 `nifty_taussig` 的当时 container ID、image ID，并记录项目 bind mount 至 `/workspace`、`/workspaces/gym-dssat-pdi`。这不能说明 image 如何构建。项目内未找到对应 Dockerfile、image history/labels、安装脚本或包 build log；本轮未查询项目外 shell history、dpkg 详细文件列表或当前容器状态。见[容器来源](../results/pdi_build_contract_035/container_provenance.json)。

## 5. 最小缺失项与下一步

最小关键缺口是：**与历史包 `dssat-pdi 4.8.0.24+2~a4ae650-1` 对应、可放在项目内审计的完整 PDI native 源码包及其 patchset/构建记录**，尤其包含 `InputModule/ipexp.for`、native PDI/ZMQ hooks、依赖声明和二进制 SHA-256 的来源绑定。取得后仍需按项目边界核对当前安装二进制，再补齐编译器版本、flags 和可在项目隔离目录执行的明确命令。可向原 Gym-DSSAT/PDI 项目或作者索取源包与构建说明；若无法恢复，应把新实现明示为独立版本的 PDI runtime 分支，先做协议/坐标兼容性实验，不能称为重建当前正式 runtime。

035 只新增审计产物。未修改运行时、源码、历史实验，未打补丁、编译、运行 PPO 或重跑旧 YC 结果。
